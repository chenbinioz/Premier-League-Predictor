"""Run the advanced goal-model trial without changing production assets."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts import advanced_goals as advanced, goal_models as goals
from scripts.backtest_goals import scores
from scripts.backtest_models import DEFAULT_SEASONS, paired_loss, replay
from scripts.shadow_forecasts import HISTORY, MAX_STATE_AGE, read_snapshot, select_targets
from src.data.state_manager import RESULT_COLUMNS, SEASON
from src.features.prematch import normalized_market


def reweight_grid(grid, target):
    return grid * (np.asarray(target) / goals.outcome_probs(grid))[goals.RESULT]


def details(test, grids):
    for i, row in enumerate(test.itertuples()):
        target = normalized_market((row.B365A, row.B365D, row.B365H))
        variants = {name: batch[i] for name, batch in grids.items()}
        # Exploratory follow-up. Retain form 1X2 and mix conditional scorelines.
        variants["conditional"] = reweight_grid(variants["ensemble"], goals.outcome_probs(variants["form"]))
        if target is not None:
            for name in ("form", "ensemble"):
                variants[name + "_market_untimed"] = reweight_grid(variants[name], target)
        for name, grid in variants.items():
            yield dict(Season=row.Season, Date=row.Date, HomeTeam=row.HomeTeam, AwayTeam=row.AwayTeam,
                       cutoff=row.cutoff_utc, estimated=row.kickoff_estimated, model=name,
                       FTHG=row.FTHG, FTAG=row.FTAG, covered=target is not None,
                       top_score=goals.top_scores(grid, 1)[0]["score"],
                       **dict(zip(goals.OUTCOMES, goals.outcome_probs(grid))),
                       **goals.metrics(grid, int(row.FTHG), int(row.FTAG)))


def evaluate(frame):
    history, output, folds = [], [], {}
    for season in ("2016/17", "2017/18", *DEFAULT_SEASONS):
        test = frame[frame.Season == season]
        train = frame[frame.Season < season]
        first = pd.to_datetime(test.cutoff_utc, utc=True).min()
        if len(test) != 380 or train.empty or not (pd.to_datetime(train.result_available_utc, utc=True) < first).all():
            raise ValueError(f"Incomplete or overlapping fold {season}")
        grids, params = advanced.predict(train, test)
        if season in DEFAULT_SEASONS:
            weights = advanced.fit_weights(history)
            grids["ensemble"] = advanced.blend(grids, weights)
            rows = pd.DataFrame(details(test, grids))
            folds[season] = dict(training=len(train), train_end=train.Date.max(), **params,
                                 weight_matches=sum(len(p) for p in history) // 2,
                                 weights=dict(zip(advanced.MODELS, weights.tolist())), scores=scores(rows))
            output.append(rows)
        # The test labels only become available for subsequent seasons.
        history.append(advanced.evidence(grids, test[["FTHG", "FTAG"]].to_numpy(dtype=int)))

    rows = pd.concat(output, ignore_index=True)
    independent = rows[~rows.model.str.endswith("_market_untimed")]
    market = rows[rows.covered & rows.model.str.endswith("_market_untimed")]

    def intervals(data, reference):
        return {metric: paired_loss(data.assign(match_log_loss=data[metric]), reference)
                for metric in ("outcome_loss", "score_loss", "joint_objective")}

    report = dict(folds=folds, independent=scores(independent), paired_vs_form=intervals(independent, "form"),
                  matched_untimed=scores(rows[rows.covered]),
                  paired_market=intervals(market, "form_market_untimed") if len(market) else {},
                  next_weights=dict(zip(advanced.MODELS, advanced.fit_weights(history).tolist())))
    return rows, report


def preview(db, frame, engine, weights):
    fixtures, latest = read_snapshot(db)
    cutoff = datetime.now(timezone.utc)
    if (not latest or latest["status"] != "ok" or
            not cutoff - MAX_STATE_AGE <= datetime.fromisoformat(latest["observed_at"]) <= cutoff):
        raise ValueError("A fresh reconciliation is required")
    engine.start_season(SEASON, {r[k] for r in fixtures for k in ("home_team", "away_team")})
    for row in fixtures:
        if row["status"] != "completed":
            continue
        if not row["result_observed_at"] or datetime.fromisoformat(row["result_observed_at"]) > cutoff:
            raise ValueError("Result unavailable at cutoff")
        data = {field: row[col] for field, col in RESULT_COLUMNS.items()}
        engine.observe(dict(data, home_team=row["home_team"], away_team=row["away_team"]))
    targets = select_targets(fixtures, {}, cutoff)
    result = dict(cutoff=cutoff.isoformat(), state_observed_at=latest["observed_at"],
                  weights=weights, forecasts={})
    if not targets:
        return result
    inputs = []
    for _, row, _ in targets:
        teams = row["home_team"], row["away_team"]
        inputs.append({**engine.features(*teams, row["match_date"]), **engine.challenger_features(*teams)})
    grids, params = advanced.predict(frame, pd.DataFrame(inputs))
    result.update(params)
    combined = advanced.blend(grids, [weights[k] for k in advanced.MODELS])
    for (key, row, kickoff), grid, base in zip(targets, combined, grids["form"], strict=True):
        if datetime.now(timezone.utc) >= kickoff:
            continue
        variants = {"ensemble": grid, "conditional": reweight_grid(grid, goals.outcome_probs(base))}
        quote = goals.live_market(row, cutoff)
        if quote is not None:
            variants["market"] = reweight_grid(grid, quote)
        entry = dict(home=row["home_team"], away=row["away_team"], kickoff=kickoff.isoformat())
        for name, matrix in variants.items():
            entry[name] = dict(probabilities=dict(zip(goals.OUTCOMES, goals.outcome_probs(matrix))),
                               top_three=goals.top_scores(matrix))
        if quote is not None:
            entry["quote_observed_at"] = row["odds_observed_at"]
        result["forecasts"][key] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preview-db", type=Path)
    args = parser.parse_args()
    raw = pd.concat([pd.read_csv(p) for p in HISTORY], ignore_index=True)
    frame, engine = replay(raw[raw.Season <= DEFAULT_SEASONS[-1]], 24, 3,
                           engine_factory=advanced.BayesianEngine, return_engine=True)
    rows, report = evaluate(frame)
    report.update(exploratory=["conditional"], horizon_hours=24, result_lag_hours=3,
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HISTORY})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "advanced_forecasts.csv", index=False)
    (args.output_dir / "advanced_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["independent"], indent=2))
    if args.preview_db:
        live = preview(args.preview_db, frame, engine, report["next_weights"])
        (args.output_dir / "advanced_preview.json").write_text(json.dumps(live, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
