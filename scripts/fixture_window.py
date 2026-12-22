"""Lightweight matchday schedule, usable before installing the modelling dependencies."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

SEASON = "2026/27"
LINEUP = timedelta(minutes=75)      # Starting elevens are normally announced an hour before kickoff.
RESULT = timedelta(minutes=115)
GIVE_UP = timedelta(hours=24)       # The daily job handles anything later.
AHEAD = timedelta(hours=5)


def tasks(db, ledger, now):
    """List (due time, kind, match id) for lineups and results that are still missing."""
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("""SELECT match_id,kickoff_at FROM fixtures_26_27 WHERE status='pending'
                               AND schedule_status!='postponed' AND kickoff_at IS NOT NULL""").fetchall()
    recorded = json.loads(ledger.read_text()).get("forecasts", {}) if ledger.exists() else {}
    out = []
    for match, start in rows:
        start = datetime.fromisoformat(start)
        if now < start and f"{SEASON}:{match}:reported" not in recorded:
            out.append((start - LINEUP, "lineup", match))
        if now < start + GIVE_UP:
            out.append((start + RESULT, "results", match))
    return sorted(out)


def windows(db, now, ledger=Path("data/live/trial/ledger.json")):
    listed = tasks(db, ledger, now)
    return {**{kind: any(k == kind and due <= now for due, k, _ in listed) for kind in ("lineup", "results")},
            "watch": any(due <= now + AHEAD for due, _, _ in listed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/live/epl_2627.db"))
    parser.add_argument("--ledger", type=Path, default=Path("data/live/trial/ledger.json"))
    args = parser.parse_args()
    for mode, due in windows(args.db, datetime.now(timezone.utc), args.ledger).items():
        print(f"{mode}={str(due).lower()}")
