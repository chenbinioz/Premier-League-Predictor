"""Full-time scores and team statistics from ESPN, used until football-data publishes a match.

Scores and statistics for the first 160 matches of 2026/27 were compared with football-data.
Every score agreed. Each statistic was identical for at least 97% of teams and never differed by more than 2.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import logging

import requests

from src.data.player_context import ESPN, team

logger = logging.getLogger(__name__)
FIELDS = {"shots": "totalShots", "sot": "shotsOnTarget", "corners": "wonCorners", "fouls": "foulsCommitted"}
FINISHED = timedelta(minutes=105)
LOOKBACK = timedelta(days=7)


def parse(board, wanted, observed):
    """Return finished matches with complete statistics. Anything partial stays pending."""
    rows = []
    for event in board.get("events", []):
        match = event["competitions"][0]
        if not match["status"]["type"].get("completed"):
            continue
        sides = {s["homeAway"]: s for s in match["competitors"]}
        key = tuple(team(sides[k]["team"]["displayName"]) for k in ("home", "away"))
        fixture = wanted.get(key)
        if fixture is None or datetime.fromisoformat(event["date"]) != datetime.fromisoformat(fixture["kickoff_at"]):
            continue
        row = dict(home_team=key[0], away_team=key[1], match_date=fixture["match_date"], status="completed",
                   result_source="espn", observed_at=observed)
        try:
            for name, side in sides.items():
                stats = {s["name"]: s.get("displayValue") for s in side["statistics"]}
                row[f"{name}_goals"] = int(side["score"])
                row.update({f"{name}_{field}": int(stats[label]) for field, label in FIELDS.items()})
        except (KeyError, TypeError, ValueError):
            logger.warning("ESPN statistics incomplete for %s v %s", *key)
            continue
        if not row["home_shots"] + row["away_shots"]:
            continue  # An all-zero box score has not been filled in yet.
        rows.append(row)
    return rows


def fetch_missing(schedule, results, now=None):
    """Look up recently finished fixtures that the main results source lacks."""
    now = now or datetime.now(timezone.utc)
    known = {(r["home_team"], r["away_team"]) for r in results}
    wanted = {(r["home_team"], r["away_team"]): r for r in schedule
              if r.get("kickoff_at") and (r["home_team"], r["away_team"]) not in known
              and FINISHED <= now - datetime.fromisoformat(r["kickoff_at"]) <= LOOKBACK}
    days = sorted({datetime.fromisoformat(r["kickoff_at"]).strftime("%Y%m%d") for r in wanted.values()})

    def day(date):
        try:
            response = requests.get(f"{ESPN}/eng.1/scoreboard?dates={date}", timeout=(5, 20))
            response.raise_for_status()
            return parse(response.json(), wanted, now.isoformat())
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("ESPN results unavailable for %s: %s", date, exc)
            return []

    if not days:
        return []
    with ThreadPoolExecutor(4) as pool:
        return [row for rows in pool.map(day, days) for row in rows]
