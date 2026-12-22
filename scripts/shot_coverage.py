"""Compare ESPN shot events with completed league results, outside all model inputs."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from src.data.player_context import ESPN, read, team
from scripts.shadow_forecasts import read_snapshot
from scripts.predict_next_gameweek import DEFAULT_DB_PATH

CACHE = ROOT / "data/player_cache/espn_shots"
BASE = ESPN + "/eng.1/"
SHOT_TYPES = {"Shot On Target", "Shot Blocked", "Shot Off Target", "Shot Hit Woodwork",
              "Goal", "Goal - Header", "Goal - Volley", "Goal - Free-kick",
              "Penalty - Scored", "Penalty - Missed", "Penalty - Saved", "Penalty - Hit Woodwork"}


def identity(event):
    competition = event["competitions"][0]
    teams = {c["homeAway"]: team(c["team"]["displayName"]) for c in competition["competitors"]}
    return teams["home"], teams["away"], datetime.fromisoformat(competition["date"])


def inspect_game(row, data):
    header = data["header"]
    game = header["competitions"][0]
    if (identity(header) != (row["home_team"],row["away_team"],datetime.fromisoformat(row["kickoff_at"]))
            or not game["status"]["type"]["completed"]):
        raise ValueError("Wrong fixture or missing full time")
    if any(int(c["score"]) != row[c["homeAway"] + "_goals"] for c in game["competitors"]):
        raise ValueError("Result mismatch")
    counts, seen = Counter(), set()
    xy = xg = 0
    for entry in data["commentary"]:
        play = entry.get("play")
        if not play or play["type"]["text"] not in SHOT_TYPES:
            continue
        name = team(play["team"]["displayName"])
        if name not in (row["home_team"],row["away_team"]) or play["id"] in seen:
            raise ValueError("Unmatched team or duplicate shot")
        seen.add(play["id"])
        counts[name] += 1
        if all(type(play.get(k)) in (float, int) and 0 <= play[k] <= 100
               for k in ("fieldPositionX","fieldPositionY")):
            xy += 1
        xg += int(any(play.get(k) is not None for k in ("expectedGoals","xG","xg")))
    official = {team(t["team"]["displayName"]): int(next(s["displayValue"] for s in t["statistics"]
                if s["name"] == "totalShots")) for t in data["boxscore"]["teams"]}
    reference = {row[k+"_team"]: row[k+"_shots"] for k in ("home","away")}
    matches_source = all(counts[c] == official[c] for c in reference)
    matches_ledger = all(counts[c] == n for c, n in reference.items())
    mismatches = {c: dict(events=counts[c], espn=official[c], ledger=n)
                  for c, n in reference.items() if not counts[c] == official[c] == n}
    return dict(espn_id=header["id"], events=len(seen), coordinates=xy, explicit_xg=xg,
                matches_source=matches_source, matches_ledger=matches_ledger,
                mismatches=mismatches, accepted=bool(seen) and len(seen) == xy and not mismatches)


def fetch(endpoint, key, refresh):
    path = CACHE / (key + ".json")
    if not path.exists():
        if not refresh:
            raise ValueError("No cached response")
        time.sleep(.5)
    return read(BASE + endpoint, path)


def audit(fixtures, refresh=False):
    games = [r for r in fixtures if r["status"] == "completed"]
    results, failures, schedule = {}, {}, {}
    for row in games:
        day, key = row["match_date"].replace("-", ""), str(row["match_id"])
        try:
            if day not in schedule:
                schedule[day] = fetch("scoreboard?dates="+day, day, refresh)["events"]
            match = row["home_team"], row["away_team"], datetime.fromisoformat(row["kickoff_at"])
            ids = [str(e["id"]) for e in schedule[day] if identity(e)==match]
            if len(ids) != 1 or not ids[0].isdigit():
                raise ValueError("Missing or ambiguous match")
            results[key] = inspect_game(row,fetch("summary?event="+ids[0], ids[0], refresh))
        except (ValueError, KeyError, StopIteration, TypeError, IndexError, requests.RequestException) as exc:
            failures[key] = str(exc)
            if getattr(getattr(exc, "response", None), "status_code", None) in (403,429):
                raise
    totals = {k:sum(x[k] for x in results.values()) for k in
              ("events","coordinates","explicit_xg","matches_source","matches_ledger","accepted")}
    return dict(source=BASE, completed=len(games), inspected=len(results), totals=totals,
                failures=failures, fixtures=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="Fetch missing completed fixtures")
    report = audit(read_snapshot(DEFAULT_DB_PATH)[0],parser.parse_args().refresh)
    print(report["totals"], len(report["failures"]))
    if not report["inspected"]:
        raise SystemExit("No matches inspected. Check completed fixtures and use --refresh to fill the cache.")
    (ROOT/"reports/shot_coverage.json").write_text(json.dumps(report,indent=2)+"\n")
