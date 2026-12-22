import io
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import shadow_forecasts as shadow
from scripts.update_live_state import merge_official_scores


class ShadowForecastTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 18, tzinfo=timezone.utc)
        self.key = f"{shadow.SEASON}:1"
        self.fixture = dict(match_id=1, home_team="Arsenal", away_team="Chelsea",
                            kickoff_at=(self.now + timedelta(hours=30)).isoformat(),
                            status="pending", schedule_status="scheduled")
        self.pair = dict(**self.fixture, trial=shadow.TRIAL, feature_contract=shadow.CONTRACT,
                         information_cutoff=self.now.isoformat(), issued_at=self.now.isoformat(),
                         state_observed_at=self.now.isoformat(),
                         probabilities={name: dict(home=.6, draw=.3, away=.1)
                                        for name in shadow.FEATURES})
        self.ledger = {self.key: self.pair}

    def test_selection_and_issuance_boundaries(self):
        select = shadow.select_targets
        self.assertEqual(len(select([self.fixture], {}, self.now)), 1)
        self.assertFalse(select([self.fixture], self.ledger, self.now))
        self.assertFalse(select([self.fixture], {}, self.now - timedelta(seconds=1)))
        kickoff = datetime.fromisoformat(self.fixture["kickoff_at"])
        self.assertFalse(select([self.fixture], {}, kickoff))
        self.assertFalse(shadow.finalize(self.ledger, kickoff))

    def test_outcome_order_and_changed_fixture(self):
        self.fixture.update(status="completed", home_goals=1, away_goals=0)
        report = shadow.evaluate(self.ledger, [self.fixture])
        self.assertAlmostEqual(report["scores"]["elo"]["log_loss"], -math.log(.6))
        self.fixture["kickoff_at"] = self.now.isoformat()
        report = shadow.evaluate(self.ledger, [self.fixture])
        self.assertEqual(report["excluded_changed_fixture"], 1)
        self.assertFalse(report["scores"])

    def test_invalid_pairs_are_excluded_together(self):
        for changes in (dict(trial="other"), dict(issued_at=self.fixture["kickoff_at"]),
                        dict(issued_at="2026-12-18T01:00:00"), dict(probabilities={}),
                        dict(state_observed_at=self.fixture["kickoff_at"])):
            with self.subTest(changes=changes):
                report = shadow.evaluate({self.key: {**self.pair, **changes}}, [self.fixture])
                self.assertEqual(report["excluded_invalid_pair"], 1)
        for value in (.5, -1, math.nan, None):
            self.pair["probabilities"]["elo"]["home"] = value
            self.assertEqual(shadow.evaluate(self.ledger, [self.fixture])["excluded_invalid_pair"], 1)

    def test_dry_run_does_not_count_candidates_as_locked(self):
        latest = {"status": "ok", "observed_at": self.now.isoformat()}
        with (TemporaryDirectory() as directory,
              patch("sys.argv", ["shadow", "--dry-run", "--ledger", str(Path(directory) / "pairs.json")]),
              patch.object(shadow, "read_snapshot", return_value=([self.fixture], latest)),
              patch.object(shadow, "generate", return_value=self.ledger),
              patch.object(shadow, "datetime", wraps=datetime) as clock,
              patch("sys.stdout", new_callable=io.StringIO) as output):
            clock.now.return_value = self.now
            shadow.main()
            report = json.loads(output.getvalue())
            self.assertEqual(report["new_pairs"], 1)
            self.assertEqual(report["locked"], 0)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_stale_writer_cannot_replace_first_pair(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.assertEqual(shadow.record_forecasts(path, self.ledger)[1], 1)
            stale = {self.key: {**self.pair, "training_hash": "different"}}
            self.assertEqual(shadow.record_forecasts(path, stale)[1], 0)
            self.assertEqual(shadow.load_ledger(path), self.ledger)


class OfficialScoreTests(unittest.TestCase):
    def test_partial_feed_keeps_stats_and_fills_only_finished_matches(self):
        result = dict(home_team="Arsenal", away_team="Chelsea", home_goals=1,
                      away_goals=0, home_shots=10)
        schedule = [
            dict(home_team="Arsenal", away_team="Chelsea", official_home_goals=1,
                 official_away_goals=0),
            dict(home_team="Chelsea", away_team="Arsenal", official_home_goals=0,
                 official_away_goals=0, match_date="2026-12-01"),
            dict(home_team="Hull", away_team="Ipswich", official_home_goals=None,
                 official_away_goals=None),
        ]
        detailed, fallback = merge_official_scores([result], schedule)
        self.assertEqual(detailed, result)
        self.assertEqual(fallback["result_source"], "premier-league-fpl")
        self.assertEqual((fallback["home_goals"], fallback["away_goals"]), (0, 0))
        self.assertNotIn("home_shots", fallback)
        with self.assertRaises(ValueError):
            merge_official_scores([{**result, "away_goals": 1}], schedule)
