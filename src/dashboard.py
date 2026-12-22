"""Read-only football data and analytics. No Streamlit dependencies."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.evaluation import common_cohort, score_candidates

ROOT = Path(__file__).resolve().parents[1]
BADGES = dict(zip(["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Coventry",
                   "Crystal Palace", "Everton", "Fulham", "Hull", "Ipswich", "Leeds", "Liverpool", "Man City",
                   "Man United", "Newcastle", "Nott'm Forest", "Tottenham", "Sunderland"],
                  [3, 7, 91, 94, 36, 8, 9, 31, 11, 54, 88, 40, 2, 14, 43, 1, 4, 17, 6, 56]))


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


@dataclass
class Season:
    games: pd.DataFrame
    teams: dict
    ratings: dict
    ledger: dict
    board: dict
    runs: pd.DataFrame

    @property
    def played(self):
        return self.games[self.games.status == "completed"]

    @property
    def upcoming(self):
        return self.games[(self.games.status == "pending") & (self.games.schedule_status != "postponed")
                          & (self.games.when > pd.Timestamp.now(tz="UTC"))]

    @property
    def verified(self):
        return common_cohort(self.games, require_market=False)

    def trials(self, row):
        return {entry["stage"]: entry for entry in self.ledger.get("forecasts", {}).values()
                if entry["match_id"] == row.match_id and entry["home"] == row.home_team
                and entry["away"] == row.away_team and pd.Timestamp(entry["kickoff"]) == row.when
                and pd.Timestamp(entry["issued"]) < row.when and row.schedule_status != "postponed"}


def read_season(db):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        fixtures = pd.read_sql_query("SELECT * FROM fixtures_26_27", conn)
        predictions = pd.read_sql_query("SELECT * FROM predictions_26_27", conn)
        teams = pd.read_sql_query("SELECT * FROM live_team_states", conn).set_index("team_name")
        runs = pd.read_sql_query("SELECT * FROM ingestion_runs ORDER BY run_id DESC LIMIT 10", conn)
    games = fixtures.merge(predictions, on="match_id", how="left", validate="one_to_one")
    games["when"] = pd.to_datetime(games.kickoff_at, utc=True, errors="coerce", format="mixed")
    games = games.sort_values(["when", "home_team"]).reset_index(drop=True)
    trial = db.parent / "trial"
    return Season(games, teams.to_dict("index"), *(read_json(trial / f"{name}.json")
                  for name in ("ratings", "ledger", "leaderboard")), runs)


def club_results(played, team):
    rows = played[(played.home_team == team) | (played.away_team == team)].copy()
    home = rows.home_team == team
    rows["Opponent"] = np.where(home, rows.away_team, rows.home_team)
    rows["Venue"] = np.where(home, "Home", "Away")
    for label, suffix in [("GF", "goals"), ("xG", "xg"), ("Shots", "shots")]:
        rows[label] = np.where(home, rows["home_" + suffix], rows["away_" + suffix])
    rows["GA"] = np.where(home, rows.away_goals, rows.home_goals)
    rows["xGA"] = np.where(home, rows.away_xg, rows.home_xg)
    rows["Result"] = np.select([rows.GF > rows.GA, rows.GF < rows.GA], ["W", "L"], default="D")
    rows["Pts"] = rows.Result.map({"W": 3, "D": 1, "L": 0})
    return rows


def standings(played, teams):
    table = []
    for team in teams:
        rows = club_results(played, team)
        table.append(dict(Club=team, P=len(rows), W=int((rows.Result == "W").sum()),
                          D=int((rows.Result == "D").sum()), L=int((rows.Result == "L").sum()),
                          GF=int(rows.GF.sum()), GD=int((rows.GF-rows.GA).sum()), Pts=int(rows.Pts.sum()),
                          Form=" ".join(rows.Result.tail(5))))
    return pd.DataFrame(table).sort_values(["Pts", "GD", "GF", "Club"],
                                         ascending=[False, False, False, True]).reset_index(drop=True)


def locked_probs(row, prefix="predicted"):
    p = np.array([getattr(row, f"{prefix}_{k}_prob") for k in ("home", "draw", "away")], float)
    return p / p.sum() if np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1) else None


def result_grid(grid, home_draw_away):
    """Reconcile score probabilities with a separately estimated outcome triplet."""
    h, a = np.indices(grid.shape)
    side = 1 + np.sign(a - h)
    totals = np.bincount(side.ravel(), weights=grid.ravel())
    return grid * (np.asarray(home_draw_away) / totals)[side]


def grid_summary(grid):
    h, a = np.indices(grid.shape)
    return {"Home": grid[h > a].sum(), "Draw": grid[h == a].sum(), "Away": grid[h < a].sum(),
            "Over 2.5": grid[h+a >= 3].sum(), "Both score": grid[(h > 0) & (a > 0)].sum(),
            "Goals": (grid * (h+a)).sum()}


def sample_scores(grid, n, seed):
    rng = np.random.default_rng(seed)
    picked = rng.choice(grid.size, size=n, p=grid.ravel()/grid.sum())
    return np.array(np.unravel_index(picked, grid.shape)).T


def simulate_table(table, matches, grids, draws, seed):
    """Keep played results fixed. Resolve residual ties randomly after GD and GF."""
    rng = np.random.default_rng(seed)
    clubs = table.Club.tolist()
    points, gd, gf = [np.tile(table[k].to_numpy(), (draws, 1)) for k in ("Pts", "GD", "GF")]
    for (home, away), grid in zip(matches, grids, strict=True):
        i, j = clubs.index(home), clubs.index(away)
        h, a = np.unravel_index(rng.choice(grid.size, size=draws, p=grid.ravel()/grid.sum()), grid.shape)
        points[:, i] += 3 * (h > a) + (h == a)
        points[:, j] += 3 * (a > h) + (h == a)
        gd[:, i] += h-a
        gd[:, j] += a-h
        gf[:, i] += h
        gf[:, j] += a
    order = np.lexsort((rng.random(points.shape), -gf, -gd, -points), axis=1)
    ranks = order.argsort(axis=1) + 1
    out = pd.DataFrame({"Club": clubs, "Current": table.Pts, "Projected": points.mean(axis=0),
                        "Title %": 100 * (ranks == 1).mean(axis=0), "Top 4 %": 100 * (ranks <= 4).mean(axis=0),
                        "Relegation %": 100 * (ranks > len(clubs)-3).mean(axis=0)})
    return out.sort_values("Projected", ascending=False).reset_index(drop=True), ranks


def match_prediction(home, away, teams, assets, date=None):
    from scripts.predict_next_gameweek import snapshot
    date = date or datetime.now(timezone.utc).date().isoformat()
    neural, ndc, xgb, blend, _ = snapshot(teams[home], teams[away], date, assets)
    return neural["grid"], {"Blend": blend, "Neural": ndc, "XGBoost": xgb}


def score_hits(value, home, away):
    """Missing or incomplete lists have no result for the affected metric."""
    scores = [s.replace(" ", "").replace("–", "-") for s in score_candidates(value)]
    result = f"{int(home)}-{int(away)}"
    return (int(result == scores[0]) if scores else np.nan,
            int(result in scores) if len(scores) == 3 else np.nan)


def performance(rows, prefix):
    p = np.array([locked_probs(row, prefix) for row in rows.itertuples()])
    y = np.sign(rows.away_goals - rows.home_goals).to_numpy(dtype=int) + 1
    return pd.DataFrame(dict(Date=rows.match_date, Home=rows.home_team, Away=rows.away_team,
                             Confidence=p.max(axis=1), Correct=(p.argmax(axis=1) == y).astype(int),
                             Loss=-np.log(p[np.arange(len(y)), y].clip(1e-15)))).reset_index(drop=True)


def remaining_grids(data, assets):
    """Forecast all pending games together, holding team strength fixed."""
    import torch
    from models.neural_dixon_coles import predict_scoreline_grid
    from scripts.predict_next_gameweek import _features, XGB_FEATURE_COLS, model_manifest

    neural, scaler, names, xgb = assets
    alpha = model_manifest()["training"]["ndc_weight"]
    features, fixtures = [], []
    last = {}
    for row in data.games[data.games.status == "pending"].itertuples():
        home, away = row.home_team, row.away_team
        day = row.match_date if pd.notna(row.when) and row.schedule_status != "postponed" else None
        # A fixture without a current date receives ordinary rest, never a stale postponement date.
        vector = _features(data.teams[home], data.teams[away], day or "2027-06-30")
        for side, club in (("Home", home), ("Away", away)):
            if not day:
                rest = 7
            elif club in last:
                rest = min(21, (pd.Timestamp(day)-last[club]).days)
            else:
                rest = vector[side+"_Rest_Days"]
            vector[side+"_Rest_Days"] = rest
            vector[side+"_Congestion_Flag"] = float(rest < 4)
            if day:
                last[club] = pd.Timestamp(day)
        vector["Rest_Diff"] = vector["Home_Rest_Days"] - vector["Away_Rest_Days"]
        vector["Congestion_Diff"] = vector["Home_Congestion_Flag"] - vector["Away_Congestion_Flag"]
        features.append(vector)
        fixtures.append((home, away))
    if not features:
        return [], []
    frame = pd.DataFrame(features)
    with torch.no_grad():
        values = torch.tensor(scaler.transform(frame[names]), dtype=torch.float32)
        params = np.column_stack([p.numpy().ravel() for p in neural(values)])
    away_draw_home = xgb.predict_proba(frame[XGB_FEATURE_COLS])
    grids = []
    for params_row, p in zip(params, away_draw_home, strict=True):
        grid = predict_scoreline_grid(*params_row, max_goals=12)
        grids.append(alpha * grid + (1-alpha) * result_grid(grid, p[::-1]))
    return fixtures, grids


def formation(players, ids):
    if len(ids) != 11 or len(set(ids)) != 11:
        raise ValueError("Select exactly eleven different players.")
    positions = [players[i]["pos"] for i in ids]
    shape = tuple(positions.count(pos) for pos in ("GK", "DEF", "MID", "FWD"))
    if shape[0] != 1 or not 3 <= shape[1] <= 5 or not 2 <= shape[2] <= 5 or not 1 <= shape[3] <= 3:
        raise ValueError("Choose one keeper, 3–5 defenders, 2–5 midfielders and 1–3 forwards.")
    return "–".join(map(str, shape[1:]))


def lineup_grid(record, ratings, chosen, params):
    """Vary player contributions around the saved forecast, fixing historical team features."""
    from scripts.goal_models import grid_for
    from scripts.player_preview import forecast
    inputs = record["inputs"].copy()
    for club, sign in [(record["home"], 1), (record["away"], -1)]:
        roster = ratings[club]
        ids = chosen[club]
        formation(roster, ids)
        for field in ("attack", "defence", "keeper", "load7", "load28"):
            old = sum(roster[str(i)][field] for i in record["lineup"][club])
            new = sum(roster[i][field] for i in ids)
            inputs["players_"+field] += sign * (new - old)
    return grid_for(forecast(params, inputs, None)["rates"])
