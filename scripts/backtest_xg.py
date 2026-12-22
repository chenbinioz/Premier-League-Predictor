"""Compare provider xG with shot proxies on the same historical fixtures."""
import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from scripts import goal_models as goals
from scripts.backtest_models import DEFAULT_SEASONS, paired_loss, replay
from scripts.backtest_goals import scores
from scripts.shadow_forecasts import HISTORY, MAX_STATE_AGE, generate, read_snapshot, select_targets
from src.data.live_fetchers import normalize_team_name, _normalise_date
from src.features.expected_goals import BASE, ADJUSTED, EXTRAS, NON_PENALTY, ExpectedGoals

ARCHIVE = ROOT / "data/backtest/understat_team_match.csv"
URL = ("https://huggingface.co/datasets/ganendraditya/understat-data/resolve/"
       "a60e8ed9ac5b84b7ab0ddf8f3be5fcb783b76ef8/processed/team_match.csv")
SHA = "bb7c4c8bbbb53ee2c5a7cb3844a85b6415a3e098afb022b556b4b777df6de90f"
SPECS = {"proxy": goals.COLUMNS, "xg_only_with_elo": ["Elo_Diff", *BASE],
         "plus_xg": goals.COLUMNS + BASE,
         "plus_adjusted": goals.COLUMNS + BASE + ADJUSTED,
         "plus_quality_finishing": goals.COLUMNS + BASE + ADJUSTED + EXTRAS,
         "plus_non_penalty": goals.COLUMNS + BASE + ADJUSTED + EXTRAS + NON_PENALTY}


def read_archive():
    if ARCHIVE.exists():
        data = ARCHIVE.read_bytes()
    else:
        response = requests.get(URL, timeout=(5, 45))
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected Understat archive digest")
    if not ARCHIVE.exists():
        ARCHIVE.write_bytes(data)
    table = pd.read_csv(ARCHIVE)
    return table[(table.league == "EPL") & table.season.between("2015/16", "2024/25")]


def match_archive(raw, table):
    index = {}
    for row in table.itertuples():
        key = row.season, row.date, normalize_team_name(row.team), row.home_away
        if key in index:
            raise ValueError(f"Duplicate team observation {key}")
        index[key] = row
    observations = {}
    shifted = 0
    for item in raw.to_dict("records"):
        season, day = item["Season"], _normalise_date(item["Date"])
        home, away = map(normalize_team_name, (item["HomeTeam"], item["AwayTeam"]))
        key = season, day, home, away
        # Some early evening fixtures are dated one calendar day later in the archive.
        dates = [day]
        if season in ("2015/16", "2016/17"):
            dates.append((date.fromisoformat(day) + timedelta(days=1)).isoformat())
        matches = []
        for stamp in dates:
            h = index.get((season, stamp, home, "h"))
            a = index.get((season, stamp, away, "a"))
            if h and a:
                matches.append((stamp, h, a))
        if len(matches) != 1 or key in observations:
            raise ValueError(f"Missing or ambiguous match {key}")
        stamp, h, a = matches[0]
        expected = (item["FTHG"], item["FTAG"])
        if ((h.goals_for, h.goals_against) != expected or (a.goals_against, a.goals_for) != expected
                or not np.allclose([h.xG, h.xGA, h.npxG, h.npxGA],
                                   [a.xGA, a.xG, a.npxGA, a.npxG], atol=1e-6, rtol=0)):
            raise ValueError(f"Conflicting scores or xG {key}")
        values = np.array([h.xG, a.xG, h.npxG, a.npxG])
        if (not np.isfinite(values).all() or (values < 0).any()
                or (values[2:] > values[:2] + 1e-6).any()):
            raise ValueError(f"Invalid xG {key}")
        shifted += stamp != day
        for team, side in ((home, "h"), (away, "a")):
            index.pop((season, stamp, team, side))
        observations[key] = dict(xg=(h.xG, a.xG), goals=expected,
                                 shots=(item.get("HS"), item.get("AS")), npxg=(h.npxG, a.npxG))
    if index:
        raise ValueError(f"{len(index)} unmatched team records")
    return observations, shifted


def enrich(frame, observations, lag_hours):
    if not np.isfinite(lag_hours) or lag_hours < 3:
        raise ValueError("xG delay must be at least the three-hour results delay")
    features = []
    if not frame.Season.is_monotonic_increasing:
        raise ValueError("Seasons out of order")
    for _, season in frame.groupby("Season", sort=False):
        state = ExpectedGoals()
        rows = list(season.itertuples())
        available = pd.to_datetime(season.result_available_utc, utc=True) + pd.Timedelta(hours=lag_hours-3)
        cutoffs = pd.to_datetime(season.cutoff_utc, utc=True)
        if not cutoffs.is_monotonic_increasing:
            raise ValueError("Forecast cutoffs out of order")
        pos = 0
        for row, cutoff in zip(rows, cutoffs):
            while pos < len(rows) and available.iloc[pos] <= cutoff and rows[pos].Date < row.Date:
                old = rows[pos]
                key = old.Season, old.Date, old.HomeTeam, old.AwayTeam
                state.observe(old.HomeTeam, old.AwayTeam, **observations[key])
                pos += 1
            features.append(state.features(row.HomeTeam, row.AwayTeam))
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(features)], axis=1)


def evaluate(frame):
    results = []
    for season in DEFAULT_SEASONS[:-1]:
        train, test = frame[frame.Season < season], frame[frame.Season == season]
        if len(test) != 380:
            raise ValueError(f"Incomplete test season {season}")
        for name, columns in SPECS.items():
            rates = goals.predict_rates(goals.fit_rates(train, columns), test)
            for row, pair in zip(test.itertuples(), rates, strict=True):
                grid = goals.grid_for(pair)
                results.append(dict(Season=season, Date=row.Date, HomeTeam=row.HomeTeam,
                                    AwayTeam=row.AwayTeam, model=name, cutoff=row.cutoff_utc,
                                    home_rate=pair[0], away_rate=pair[1],
                                    **dict(zip(goals.OUTCOMES, goals.outcome_probs(grid))),
                                    **goals.metrics(grid, int(row.FTHG), int(row.FTAG))))
    rows = pd.DataFrame(results)
    paired = {metric: paired_loss(rows.assign(match_log_loss=rows[metric]), "proxy")
              for metric in ("outcome_loss", "score_loss", "joint_objective")}
    return rows, dict(pooled=scores(rows), paired_vs_proxy=paired,
                      seasons={s: scores(g) for s, g in rows.groupby("Season")})


def live_preview(frame, db_path):
    """Cross-provider experiment only. Never modify the DB or forecast ledger."""
    fixtures, latest = read_snapshot(db_path)
    cutoff = datetime.now(timezone.utc)
    if (not latest or latest["status"] != "ok" or
            not cutoff - MAX_STATE_AGE <= datetime.fromisoformat(latest["observed_at"]) <= cutoff):
        raise ValueError("Live preview requires a fresh successful ingestion")
    targets = select_targets(fixtures, {}, cutoff)
    preview = generate(fixtures, targets, cutoff, latest["observed_at"]) if targets else {}
    state = ExpectedGoals()
    observed = [row for row in fixtures if row["status"] == "completed"]
    for row in observed:
        if (row["xg_source"] != "football-data" or not row["result_observed_at"]
                or datetime.fromisoformat(row["result_observed_at"]) > cutoff):
            raise ValueError(f"Missing or incompatible live xG for {row['match_id']}")
        state.observe(row["home_team"], row["away_team"], (row["home_xg"], row["away_xg"]),
                      (row["home_goals"], row["away_goals"]), (row["home_shots"], row["away_shots"]))
    models = {name: goals.fit_rates(frame, SPECS[name]) for name in ("proxy", "plus_xg")}
    output = {}
    for key, row, kickoff in targets:
        inputs = {**preview[key]["features"], **state.features(row["home_team"], row["away_team"])}
        variants = {}
        for name, model in models.items():
            rates = goals.predict_rates(model, pd.DataFrame([inputs]))[0].tolist()
            grid = goals.grid_for(rates)
            variants[name] = dict(rates=rates, top_three=goals.top_scores(grid),
                                  probabilities=dict(zip(goals.OUTCOMES, goals.outcome_probs(grid))))
        if datetime.now(timezone.utc) < kickoff:
            output[key] = dict(home=row["home_team"], away=row["away_team"], kickoff=kickoff.isoformat(),
                               inputs={k: inputs[k] for k in SPECS["plus_xg"]}, variants=variants)
    return dict(cutoff=cutoff.isoformat(), training_end=frame.Season.max(), source="football-data",
                observed_matches=len(observed), forecasts=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lag-hours", type=float, default=24)
    parser.add_argument("--preview-db", type=Path, help="Optionally preview live fixtures in read-only mode")
    args = parser.parse_args()
    raw = pd.concat([pd.read_csv(p) for p in HISTORY], ignore_index=True)
    raw = raw[raw.Season.between("2015/16", "2024/25")]
    observations, shifted = match_archive(raw, read_archive())
    frame = enrich(replay(raw, 24, 3), observations, args.lag_hours)
    rows, report = evaluate(frame)
    report.update(source=URL, sha256=SHA, matches=len(observations), shifted_dates=shifted,
                  horizon_hours=24, xg_lag_hours=args.lag_hours, features=SPECS)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output_dir / "xg_forecasts.csv", index=False)
    (args.output_dir / "xg_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.preview_db:
        preview = live_preview(frame, args.preview_db)
        (args.output_dir / "xg_preview.json").write_text(json.dumps(preview, indent=2, allow_nan=False) + "\n")
    for model, values in report["pooled"].items():
        print(model, values["outcome_loss"], values["score_loss"], values["joint_objective"])


if __name__ == "__main__":
    main()
