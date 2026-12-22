"""Lightweight schedule gate, usable before installing the modelling dependencies."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3


def windows(db, now):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("""SELECT kickoff_at FROM fixtures_26_27 WHERE status='pending'
                               AND schedule_status!='postponed' AND kickoff_at IS NOT NULL""")
        offsets = [datetime.fromisoformat(row[0]) - now for row in rows]
    return {"lineup": any(timedelta() < t <= timedelta(minutes=90) for t in offsets),
            "results": any(-timedelta(hours=24) <= t <= -timedelta(minutes=105) for t in offsets)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/live/epl_2627.db"))
    args = parser.parse_args()
    for mode, due in windows(args.db, datetime.now(timezone.utc)).items():
        print(f"{mode}={str(due).lower()}")
