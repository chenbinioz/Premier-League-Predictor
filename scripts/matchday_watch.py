"""Stay running through a matchday, publishing confirmed lineups and results as they appear.

GitHub often starts scheduled jobs hours late. One long job that sleeps between kickoffs is
far less exposed to that than many short ones. Runs only on a disposable Actions checkout,
because each step begins by resetting the working tree to the published branch.
"""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fixture_window import tasks

DB = ROOT / "data/live/epl_2627.db"
LEDGER = ROOT / "data/live/trial/ledger.json"
BUDGET = timedelta(hours=5, minutes=20)  # Actions stops jobs after six hours.
POLL = timedelta(minutes=5)
COMMANDS = {
    "lineup": [["scripts/forecast_cycle.py", "lineup", "--preview-dir", "player-report"]],
    "results": [["scripts/forecast_cycle.py", "results", "--reconcile"],
                ["scripts/audit_project.py", "--strict", "--output", "reports/latest_audit.json"]],
}
FILES = {"lineup": ["data/live/trial/*.json"],
         "results": ["data/live/epl_2627.db", "data/live/trial/*.json", "reports/latest_audit.json"]}
MESSAGES = {"lineup": "auto: record pre-kickoff lineup trials",
            "results": "auto: publish matchday results and ratings"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def latest():
    git("fetch", "--quiet", "origin", "main")
    git("reset", "--hard", "--quiet", "origin/main")


def daily_running():
    """The daily job publishes the same files, so give way to it."""
    result = subprocess.run(["gh", "run", "list", "--workflow", "epl_live_pipeline.yml", "--branch", "main",
                             "--status", "in_progress", "--json", "databaseId"],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print("::warning::Could not check the daily job:", result.stderr.strip()[:200], flush=True)
        return True
    return bool(json.loads(result.stdout))


def outstanding(kind, now):
    return {match for due, k, match in tasks(DB, LEDGER, now) if k == kind and due <= now}


def publish(kind, now):
    """Run one stage. Push only when it recorded something new."""
    before = outstanding(kind, now)
    for command in COMMANDS[kind]:
        done = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True)
        if done.returncode:
            print(f"::warning::{kind} failed: {done.stderr.strip()[-600:]}", flush=True)
            return False
    found = before - outstanding(kind, now)
    print(f"{now:%H:%M} {kind}: {len(found)} of {len(before)} recorded", flush=True)
    if found and not daily_running():
        git("add", *FILES[kind])
        git("commit", "--quiet", "-m", MESSAGES[kind])
        git("push", "--quiet", "origin", "HEAD:main")
    return True


def watch(clock=lambda: datetime.now(timezone.utc), sleep=time.sleep, budget=BUDGET):
    deadline = clock() + budget
    ok = True
    while (now := clock()) < deadline:
        latest()
        due = {k for when, k, _ in tasks(DB, LEDGER, now) if when <= now}
        if due and not daily_running():
            for kind in ("lineup", "results"):
                if kind in due:
                    try:
                        ok = publish(kind, clock())
                    except subprocess.CalledProcessError as exc:
                        ok = False
                        print(f"::warning::Could not publish {kind}: {exc.stderr[-300:]}", flush=True)
                    latest()
        now = clock()
        ahead = [max(when, now + POLL) for when, _, _ in tasks(DB, LEDGER, now)]
        if not ahead or min(ahead) >= deadline:
            break
        wake = min(ahead)
        print(f"{now:%H:%M} next check {wake:%H:%M} UTC", flush=True)
        sleep(max(0, (wake - now).total_seconds()))
    return ok


if __name__ == "__main__":
    if os.getenv("GITHUB_ACTIONS") != "true":
        sys.exit("This discards local changes, so it runs only in GitHub Actions.")
    sys.exit(not watch())
