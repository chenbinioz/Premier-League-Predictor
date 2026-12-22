"""Keep a local copy of the data published on GitHub without touching the working tree.

Git fetches main into a private ref, then the data files of that single commit are copied to
data/synced/. Branches, uncommitted changes and data/live/ are never modified.
"""
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import threading

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/synced"
SOURCE = "data/live"
DEFAULT = f"{SOURCE}/epl_2627.db"
REF = "refs/matchday/main"
INTERVAL = 300


def git(root, *args, text=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=text,
                          timeout=90, env=env).stdout


def database(folder=FOLDER, root=ROOT):
    """A custom LIVE_DB_PATH wins. Otherwise use the synced copy once there is one."""
    chosen = os.getenv("LIVE_DB_PATH", DEFAULT)
    synced = folder / "epl_2627.db"
    return synced if chosen == DEFAULT and synced.exists() else root / chosen


def status(folder=FOLDER):
    path = folder / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _write(path, text):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def validate(folder):
    with closing(sqlite3.connect((folder / "epl_2627.db").as_uri() + "?mode=ro", uri=True)) as conn:
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Downloaded database is damaged")
        if conn.execute("SELECT COUNT(*) FROM fixtures_26_27").fetchone()[0] != 380:
            raise ValueError("Downloaded database is incomplete")
    for path in folder.glob("trial/*.json"):
        json.loads(path.read_text())


def sync(folder=FOLDER, root=ROOT):
    """Copy the latest published data. On any failure keep the previous copy and record why."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(folder / ".lock"), timeout=0):
            state = status(folder)
            state["checked_at"] = datetime.now(timezone.utc).isoformat()
            try:
                git(root, "fetch", "--quiet", "--no-tags", "origin", f"+refs/heads/main:{REF}")
                commit = git(root, "rev-parse", REF).strip()
                if commit != state.get("commit") or not (folder / "epl_2627.db").exists():
                    names = git(root, "ls-tree", "-r", "--name-only", commit, "--", SOURCE).split()
                    with tempfile.TemporaryDirectory(dir=folder) as temporary:
                        staged = Path(temporary)
                        for name in names:
                            target = staged / Path(name).relative_to(SOURCE)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(git(root, "show", f"{commit}:{name}", text=False))
                        validate(staged)
                        for name in names:
                            relative = Path(name).relative_to(SOURCE)
                            target = folder / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            if not target.exists() or target.read_bytes() != (staged / relative).read_bytes():
                                shutil.move(staged / relative, target)
                    state.update(commit=commit, changed_at=state["checked_at"],
                                 published_at=git(root, "show", "-s", "--format=%cI", commit).strip())
                state["error"] = None
            except (subprocess.SubprocessError, OSError, ValueError, sqlite3.Error) as exc:
                state["error"] = (getattr(exc, "stderr", None) or str(exc)).strip()[-300:]
            _write(folder / "status.json", json.dumps(state))
            return state
    except Timeout:
        return status(folder)  # Another process is already syncing.


def start(interval=INTERVAL):
    """Sync in a daemon thread for as long as the app runs."""
    stop = threading.Event()

    def loop():
        while True:
            try:
                sync()
            except Exception as exc:  # The next attempt may work, so never let the thread die.
                print(f"Live sync failed: {exc}", flush=True)
            if stop.wait(interval):
                return

    threading.Thread(target=loop, name="live-sync", daemon=True).start()
    return stop
