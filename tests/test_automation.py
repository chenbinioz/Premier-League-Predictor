from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import matchday_watch as watch
from scripts.fixture_window import tasks, windows
from scripts.update_live_state import await_statistics
from src import live_sync
from src.data.espn_results import fetch_missing, parse

KICKOFF = datetime(2026, 12, 26, 15, tzinfo=timezone.utc)


def database(path, status="pending", rows=1):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE fixtures_26_27(match_id INTEGER, kickoff_at TEXT, status TEXT, schedule_status TEXT)")
        conn.executemany("INSERT INTO fixtures_26_27 VALUES (?,?,?,'scheduled')",
                         [(i + 1, KICKOFF.isoformat(), status) for i in range(rows)])
    conn.close()


def board(completed=True, shots="12"):
    def side(where, name, score):
        stats = dict(totalShots=shots, shotsOnTarget="5", wonCorners="4", foulsCommitted="9")
        return dict(homeAway=where, team=dict(displayName=name), score=score,
                    statistics=[dict(name=k, displayValue=v) for k, v in stats.items() if v is not None])
    match = dict(status=dict(type=dict(completed=completed)),
                 competitors=[side("home", "Everton", "2"), side("away", "Sunderland", "1")])
    return dict(events=[dict(date="2026-12-26T15:00Z", competitions=[match])])


class EspnTests(unittest.TestCase):
    fixture = dict(home_team="Everton", away_team="Sunderland", match_date="2026-12-26", kickoff_at=KICKOFF.isoformat())
    wanted = {("Everton", "Sunderland"): fixture}

    def test_only_complete_finished_matches(self):
        row, = parse(board(), self.wanted, "now")
        self.assertEqual((row["home_goals"], row["away_goals"], row["home_shots"], row["away_fouls"]), (2, 1, 12, 9))
        for data in (board(completed=False), board(shots=None), board(shots="0")):
            self.assertEqual(parse(data, self.wanted, "now"), [])
        moved = {("Everton", "Sunderland"): {**self.fixture, "kickoff_at": "2026-12-27T15:00:00+00:00"}}
        self.assertEqual(parse(board(), moved, "now"), [])

    def test_requests_only_recent_gaps(self):
        with patch("src.data.espn_results.requests.get") as get:
            get.return_value.json.return_value = board()
            self.assertEqual(fetch_missing([self.fixture], [], KICKOFF + timedelta(minutes=60)), [])
            self.assertEqual(fetch_missing([self.fixture], [self.fixture], KICKOFF + timedelta(hours=3)), [])
            get.assert_not_called()
            self.assertEqual(len(fetch_missing([self.fixture], [], KICKOFF + timedelta(hours=3))), 1)

    def test_bare_scores_wait_for_statistics(self):
        bare = {**self.fixture, "home_goals": 2, "away_goals": 1}
        for hours, shots, expected in ((3, None, 0), (3, 12, 1), (49, None, 1)):
            kept = await_statistics([{**bare, "home_shots": shots}], [self.fixture], KICKOFF + timedelta(hours=hours))
            self.assertEqual(len(kept), expected)


class WatchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db, self.ledger = Path(folder.name) / "live.db", Path(folder.name) / "ledger.json"
        database(self.db)

    def test_windows_follow_kickoff(self):
        for minutes, lineup, results, active in ((-600, False, False, False), (-300, False, False, True),
                                                 (-60, True, False, True), (30, False, False, True),
                                                 (120, False, True, True), (1500, False, False, False)):
            state = windows(self.db, KICKOFF + timedelta(minutes=minutes), self.ledger)
            self.assertEqual((state["lineup"], state["results"], state["watch"]), (lineup, results, active), minutes)

    def test_recorded_lineup_is_not_requested_again(self):
        self.ledger.write_text(json.dumps(dict(forecasts={"2026/27:1:reported": {}})))
        self.assertEqual([k for _, k, _ in tasks(self.db, self.ledger, KICKOFF - timedelta(hours=1))], ["results"])

    def test_one_run_covers_lineup_and_result(self):
        clock = [KICKOFF - timedelta(hours=2)]
        done = []

        def publish(kind, now):
            done.append((kind, now))
            if kind == "lineup":
                self.ledger.write_text(json.dumps(dict(forecasts={"2026/27:1:reported": {}})))
            elif len(done) == 3:  # The first results check comes too early.
                with sqlite3.connect(self.db) as conn:
                    conn.execute("UPDATE fixtures_26_27 SET status='completed'")
                conn.close()
            return True

        def sleep(seconds):
            clock[0] += timedelta(seconds=seconds)

        with patch.multiple(watch, DB=self.db, LEDGER=self.ledger, latest=lambda: None,
                            daily_running=lambda: False, publish=publish), patch("builtins.print"):
            self.assertTrue(watch.watch(lambda: clock[0], sleep))
        self.assertEqual(done, [("lineup", KICKOFF - timedelta(minutes=75)), ("results", KICKOFF + timedelta(minutes=115)),
                                ("results", KICKOFF + timedelta(minutes=120))])


class SyncTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.origin, self.clone = Path(folder.name) / "origin", Path(folder.name) / "clone"
        self.data = self.origin / "data/live"
        (self.data / "trial").mkdir(parents=True)
        database(self.data / "epl_2627.db", rows=380)
        (self.data / "trial/ledger.json").write_text('{"forecasts": {}}')
        self.git(self.origin, "init", "-q", "-b", "main")
        self.commit()
        self.git(Path(folder.name), "clone", "-q", str(self.origin), str(self.clone))
        self.folder = self.clone / "data/synced"

    def git(self, where, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=where, check=True,
                       capture_output=True)

    def commit(self):
        self.git(self.origin, "add", ".")
        self.git(self.origin, "commit", "-qm", "data")

    def test_updates_without_touching_the_checkout(self):
        self.assertIsNone(live_sync.sync(self.folder, self.clone)["error"])
        before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.clone)
        (self.data / "trial/ledger.json").write_text('{"forecasts": {"new": 1}}')
        self.commit()
        live_sync.sync(self.folder, self.clone)
        self.assertIn("new", (self.folder / "trial/ledger.json").read_text())
        self.assertNotIn("new", (self.clone / "data/live/trial/ledger.json").read_text())
        self.assertEqual(before, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.clone))

    def test_bad_data_or_lost_connection_keeps_last_copy(self):
        good = live_sync.sync(self.folder, self.clone)["commit"]
        saved = (self.folder / "epl_2627.db").read_bytes()
        (self.data / "epl_2627.db").write_bytes(b"broken")
        self.commit()
        state = live_sync.sync(self.folder, self.clone)
        self.assertTrue(state["error"])
        self.git(self.clone, "remote", "set-url", "origin", str(self.origin) + "-missing")
        state = live_sync.sync(self.folder, self.clone)
        self.assertTrue(state["error"])
        self.assertEqual((state["commit"], (self.folder / "epl_2627.db").read_bytes()), (good, saved))

    def test_custom_database_takes_priority(self):
        live_sync.sync(self.folder, self.clone)
        with patch.dict(os.environ, {"LIVE_DB_PATH": live_sync.DEFAULT}):
            self.assertEqual(live_sync.database(self.folder, self.clone), self.folder / "epl_2627.db")
        with patch.dict(os.environ, {"LIVE_DB_PATH": "other.db"}):
            self.assertEqual(live_sync.database(self.folder, self.clone), self.clone / "other.db")
