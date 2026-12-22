"""Season-forward projected-lineup experiment using only earlier FPL appearances."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import requests

from scripts import goal_models as goals
from scripts.backtest_models import replay, paired_loss
from scripts.backtest_goals import scores
from scripts.shadow_forecasts import HISTORY
from src.data.live_fetchers import normalize_team_name
from src.features.players import Squad, COLUMNS, differences

CACHE = ROOT / "data/player_cache"
HASHES = {
    "2022-23": "b78a6d0456141f9033c32fc4122931baae780ac4a4938683451b1fce7a4fdd15",
    "2023-24": "e9c09c8856f1c86b4f920f46ddd5033af83409439dfda53be925df2a3e7c8a9e",
    "2024-25": "5bbbcba6353b4c72ad273adcc8e3aa451946a826564679788f45b1cb3325b84e",
    "2025-26": "0d09f1f1cb1b5520ec8e2f25238aa652efe2a263d8ca7cb2b6538b27bf86727d",
}
FIELDS = ["minutes", "starts", "goals_scored", "assists", "expected_goals", "expected_assists",
          "expected_goals_conceded", "goals_conceded", "saves"]


def load_players(year):
    path = CACHE / f"{year}.csv"
    if not path.exists():
        url = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{year}/gws/merged_gw.csv"
        r = requests.get(url, timeout=(5, 45))
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        if hashlib.sha256(r.content).hexdigest() != HASHES[year]:
            raise ValueError(f"Archive changed for {year}. Review before updating the digest.")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[year]:
        raise ValueError(f"Invalid archive for {year}")
    df = pd.read_csv(path, low_memory=False).drop_duplicates()
    df = df[(df.position != "AM") & ((df.minutes > 0) | (df.starts == 1))].copy()
    if df.duplicated(["fixture", "element"]).any() or df[FIELDS].isna().any().any():
        raise ValueError("Conflicting or missing player stats")
    df.team = df.team.replace({"Sheffield Utd": "Sheffield United"}).map(normalize_team_name)
    df.kickoff_time = pd.to_datetime(df.kickoff_time, utc=True)
    df = df.rename(columns={"element": "id", "position": "pos"})
    matches = {}
    for _, group in df.groupby("fixture"):
        if group.kickoff_time.nunique() != 1:
            raise ValueError("Inconsistent player fixture times")
        when = group.kickoff_time.iloc[0]
        sides = [group[group.was_home == side] for side in (True, False)]
        if any(s.team.nunique() != 1 for s in sides):
            raise ValueError("Team mismatch in archive")
        key = tuple(s.team.iloc[0] for s in sides)
        if key in matches:
            raise ValueError("Duplicate fixture")
        matches[key] = (when, tuple(group.team_h_score.unique()), tuple(group.team_a_score.unique()),
                        [s[["id", "pos", *FIELDS]].to_dict("records") for s in sides])
    return matches


def enrich(frame, matches):
    squads = defaultdict(Squad)
    pending = []
    output = []
    invalid = 0
    for row in frame.itertuples():
        key = (row.HomeTeam, row.AwayTeam)
        when, hg, ag, players = matches[key]
        scheduled = pd.Timestamp(row.kickoff_utc)
        if (not pd.Timedelta(0) <= when - scheduled <= pd.Timedelta(minutes=30)
                or hg != (row.FTHG,) or ag != (row.FTAG,)):
            raise ValueError(f"FPL fixture disagreement {key} {when} {row.kickoff_utc} {hg} {ag}")
        cutoff = pd.Timestamp(row.cutoff_utc)
        while pending and pending[0][0] <= cutoff:
            _, played, teams, sides = pending.pop(0)
            for team, side in zip(teams, sides):
                squads[team].observe(played, side)
        if all(len(squads[t].history) >= 5 for t in key):
            home, away = (squads[t].lineup(scheduled) for t in key)
            if home and away:
                output.append(dict(row._asdict(), **differences(home, away)))
        # Post-match starter flags never enter the prediction for this fixture.
        if all(sum(p["starts"] for p in s) == 11 for s in players):
            pending.append((when + pd.Timedelta(hours=24), when, key, players))
        else:
            invalid += 1
    return pd.DataFrame(output), invalid


def evaluate(frame):
    rows, folds = [], {}
    for season in sorted(frame.Season.unique())[1:]:
        train, test = frame[frame.Season < season], frame[frame.Season == season]
        folds[season] = dict(train=len(train), test=len(test))
        for model, cols in (("form", goals.COLUMNS), ("squad", goals.COLUMNS + COLUMNS)):
            rates = goals.predict_rates(goals.fit_rates(train, cols), test)
            for row, pair in zip(test.itertuples(), rates, strict=True):
                grid = goals.grid_for(pair)
                rows.append(dict(Season=season, Date=row.Date, HomeTeam=row.HomeTeam, AwayTeam=row.AwayTeam,
                                 model=model, cutoff=row.cutoff_utc, home_rate=pair[0], away_rate=pair[1],
                                 **goals.metrics(grid, int(row.FTHG), int(row.FTAG))))
    results = pd.DataFrame(rows)
    paired = {m: paired_loss(results.assign(match_log_loss=results[m]), "form")
              for m in ("outcome_loss", "score_loss", "joint_objective")}
    return results, dict(folds=folds, pooled=scores(results), paired=paired,
                         seasons={s: scores(g) for s, g in results.groupby("Season")})


def export_rates(frame, columns=None):
    if columns is None:
        columns = goals.COLUMNS + COLUMNS
    result = []
    for scaler, model in goals.fit_rates(frame, columns):
        coef = model.coef_ / scaler.scale_
        result.append(dict(intercept=float(model.intercept_ - coef @ scaler.mean_),
                           coefficients=dict(zip(columns, coef.tolist()))))
    return result


def training_players(frame):
    eligible, skipped = [], {}
    for year in HASHES:
        season = year.replace("-", "/")
        matches = load_players(year)
        subset = frame[frame.Season == season]
        if len(matches) != 380 or len(subset) != 380:
            raise ValueError(f"Incomplete season {year}")
        data, skipped[year] = enrich(subset, matches)
        eligible.append(data)
    return pd.concat(eligible, ignore_index=True), skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.concat([pd.read_csv(path) for path in HISTORY], ignore_index=True)
    frame = replay(raw[raw.Season <= "2025/26"], 24, 3)
    training, skipped = training_players(frame)
    rows, report = evaluate(training)
    report["preview_rates"] = export_rates(training)
    report.update(inputs=HASHES, invalid_lineups=skipped, features=COLUMNS, assumed_player_delay_hours=24)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output_dir / "player_forecasts.csv", index=False)
    (args.output_dir / "player_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["pooled"])


if __name__ == "__main__":
    main()
