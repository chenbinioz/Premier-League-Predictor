"""Record and evaluate paired Elo and opponent-adjusted forecasts."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import goal_models
from scripts.backtest_challengers import form_columns
from scripts.backtest_models import OUTCOMES, replay
from scripts.train_models import labels, score
from src.data.state_manager import RESULT_COLUMNS, SEASON, digest
from src.features.prematch import CONTRACT

LEDGER = ROOT / "data/live/shadow_forecasts.json"
HISTORY = [ROOT / "data/backtest/epl_1516.csv", ROOT / "data/raw/epl_10_seasons_raw.csv"]
FEATURES = {"elo": ["Elo_Diff"], "elo_form_10": ["Elo_Diff", *form_columns(10)]}
TRIAL = "elo-form-10-v1"
FORECAST_WINDOW = timedelta(hours=30)
MAX_STATE_AGE = timedelta(hours=36)


def load_ledger(path):
    return json.loads(path.read_text()) if path.exists() else {}


def record_forecasts(path, forecasts):
    """Serialize the read/merge/replace so concurrent runs retain the first pair."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The ledger inode changes on replacement, so lock a separate file.
    with FileLock(str(path) + ".lock"):
        ledger = load_ledger(path)
        new = {key: value for key, value in forecasts.items() if key not in ledger}
        if any(not valid_pair(key, pair) for key, pair in new.items()):
            raise ValueError("Cannot lock an invalid forecast pair")
        if new:
            ledger.update(new)
            write_ledger(path, ledger)
        return ledger, len(new)


def write_ledger(path, ledger):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(path)


def read_snapshot(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        fixtures = [dict(row) for row in conn.execute(
            "SELECT * FROM fixtures_26_27 ORDER BY match_date, home_team, away_team"
        )]
        latest = conn.execute(
            "SELECT status, observed_at FROM ingestion_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return fixtures, latest


def select_targets(fixtures, ledger, cutoff):
    targets = []
    for row in fixtures:
        key = f"{SEASON}:{row['match_id']}"
        if key in ledger or row["status"] != "pending" or row["schedule_status"] == "postponed":
            continue
        if not row.get("kickoff_at"):
            continue
        kickoff = datetime.fromisoformat(row["kickoff_at"])
        if cutoff < kickoff <= cutoff + FORECAST_WINDOW:
            targets.append((key, row, kickoff))
    return targets


def generate(fixtures, targets, cutoff, state_observed_at, *, extra_columns=()):
    history = pd.concat([pd.read_csv(path) for path in HISTORY], ignore_index=True)
    history = history[history.Season < SEASON]
    # Reuse the historical cutoff for training and replay the exact same
    # chronological observations into the engine for live feature generation.
    training, engine = replay(history, 24, 3, return_engine=True)
    engine.start_season(SEASON, {row[side] for row in fixtures for side in ("home_team", "away_team")})
    observed = [row for row in fixtures if row["status"] == "completed"]
    for row in observed:
        timestamp = row.get("result_observed_at")
        if not timestamp or datetime.fromisoformat(timestamp) > cutoff:
            raise ValueError(f"Result lacks an observation available at issuance for fixture {row['match_id']}")
        observation = {field: row[column] for field, column in RESULT_COLUMNS.items()}
        engine.observe({**observation, "home_team": row["home_team"], "away_team": row["away_team"]})
    rates = goal_models.fit_rates(training)
    y = labels(training)
    models = {
        name: make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(training[columns], y)
        for name, columns in FEATURES.items()
    }
    training_hash = digest(training[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
                                     *goal_models.COLUMNS]].to_dict("records"))
    forecasts = {}
    for key, row, kickoff in targets:
        home, away = row["home_team"], row["away_team"]
        features = {
            **engine.features(home, away, row["match_date"]),
            **engine.challenger_features(home, away),
        }
        inputs = {column: features[column] for column in (*goal_models.COLUMNS, *extra_columns)}
        forecasts[key] = {
            "trial": TRIAL, "feature_contract": CONTRACT, "training_hash": training_hash,
            "training_matches": len(training), "home_team": home, "away_team": away,
            "match_id": row["match_id"], "kickoff_at": kickoff.isoformat(),
            "information_cutoff": cutoff.isoformat(), "state_observed_at": state_observed_at,
            "features": inputs,
            "goals": goal_models.snapshot(rates, inputs, row, cutoff),
            "probabilities": {
                name: dict(zip(OUTCOMES, model.predict_proba(pd.DataFrame([inputs])[FEATURES[name]])[0]))
                for name, model in models.items()
            },
        }
    return forecasts


def finalize(forecasts, issued_at):
    ready = {}
    for key, forecast in forecasts.items():
        kickoff = datetime.fromisoformat(forecast["kickoff_at"])
        if issued_at < kickoff:
            ready[key] = {**forecast, "issued_at": issued_at.isoformat(),
                          "lead_hours": (kickoff - issued_at).total_seconds() / 3600}
    return ready


def valid_pair(key, forecast):
    try:
        if (key != f"{SEASON}:{forecast['match_id']}" or forecast["trial"] != TRIAL
                or forecast["feature_contract"] != CONTRACT):
            return False
        observed, cutoff, issued, kickoff = (
            datetime.fromisoformat(forecast[field])
            for field in ("state_observed_at", "information_cutoff", "issued_at", "kickoff_at")
        )
        if any(t.tzinfo is None for t in (observed, cutoff, issued, kickoff)):
            return False
        if not (cutoff - MAX_STATE_AGE <= observed <= cutoff <= issued < kickoff
                <= cutoff + FORECAST_WINDOW):
            return False
        for name in FEATURES:
            probabilities = forecast["probabilities"][name]
            values = [probabilities[outcome] for outcome in OUTCOMES]
            if (set(probabilities) != set(OUTCOMES)
                    or not all(isinstance(p, (int, float)) and not isinstance(p, bool)
                               and 0 <= p <= 1 for p in values)
                    or not math.isclose(sum(values), 1.0)):
                return False
        return bool(forecast["home_team"] and forecast["away_team"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def evaluate(ledger, fixtures):
    results = {row["match_id"]: row for row in fixtures}
    outcomes, pairs = [], []
    goal_scores = {"independent": [], "independent_matched": [], "market": []}
    invalid_goals = 0
    pending = excluded = invalid = 0
    for key, forecast in ledger.items():
        if not valid_pair(key, forecast):
            invalid += 1
            continue
        row = results.get(forecast["match_id"])
        if (row is None or row.get("schedule_status") == "postponed" or not row.get("kickoff_at") or
            (row["home_team"], row["away_team"]) != (forecast["home_team"], forecast["away_team"]) or
            datetime.fromisoformat(row["kickoff_at"]) != datetime.fromisoformat(forecast["kickoff_at"])):
            excluded += 1
            continue
        if row["status"] != "completed":
            pending += 1
            continue
        outcomes.append(int(np.sign(row["home_goals"] - row["away_goals"])) + 1)
        pairs.append(forecast["probabilities"])
        if "goals" in forecast:
            try:
                grids = goal_models.replay_snapshot(
                    forecast["goals"], datetime.fromisoformat(forecast["information_cutoff"])
                )
                measured = {name: goal_models.metrics(grid, row["home_goals"], row["away_goals"])
                            for name, grid in grids.items()}
            except (KeyError, TypeError, ValueError, OverflowError):
                invalid_goals += 1
                continue
            goal_scores["independent"].append(measured["independent"])
            if "market" in measured:
                goal_scores["independent_matched"].append(measured["independent"])
                goal_scores["market"].append(measured["market"])
    scores = {
        name: score(np.array(outcomes), [[pair[name][outcome] for outcome in OUTCOMES] for pair in pairs])
        for name in FEATURES
    } if pairs else {}
    return {"locked": len(ledger), "scored": len(pairs), "pending": pending,
            "excluded_changed_fixture": excluded, "excluded_invalid_pair": invalid, "scores": scores,
            "excluded_invalid_goals": invalid_goals,
            "goal_scores": {name: goal_models.summarize(data) for name, data in goal_scores.items()},
            "log_loss_delta_vs_elo": scores["elo_form_10"]["log_loss"] - scores["elo"]["log_loss"]
            if scores else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data/live/epl_2627.db")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    ledger = load_ledger(args.ledger)
    fixtures, latest = read_snapshot(args.db)
    if args.evaluate:
        print(json.dumps(evaluate(ledger, fixtures), indent=2))
        return
    cutoff = datetime.now(timezone.utc)
    if (not latest or latest["status"] != "ok" or
        not cutoff - MAX_STATE_AGE <= datetime.fromisoformat(latest["observed_at"]) <= cutoff):
        raise ValueError("A successful reconciliation within 36 hours is required")
    targets = select_targets(fixtures, ledger, cutoff)
    forecasts = generate(fixtures, targets, cutoff, latest["observed_at"]) if targets else {}
    forecasts = finalize(forecasts, datetime.now(timezone.utc))
    count = len(forecasts)
    if forecasts and not args.dry_run:
        ledger, count = record_forecasts(args.ledger, forecasts)
    print(json.dumps({"new_pairs": count, "dry_run": args.dry_run,
                      **evaluate(ledger, fixtures)}, indent=2))


if __name__ == "__main__":
    main()
