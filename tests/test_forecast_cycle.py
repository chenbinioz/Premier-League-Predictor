from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import forecast_cycle as cycle
from scripts.check_production import check
from scripts.trial_evaluation import leaderboard, monitor, seal, settled
from scripts.trial_models import INPUTS

NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
MONTH = "2026-12"


def rates():
    return [dict(intercept=.2, coefficients={}) for _ in range(2)]


class ForecastCycleTests(unittest.TestCase):
    def setUp(self):
        self.state = {k: {} for k in cycle.EMPTY}
        stamp = (NOW - timedelta(days=1)).isoformat()
        self.state["months"][MONTH] = seal(dict(fitted_at=stamp, form=rates(), dynamic=rates(),
                                                fraction=.05, dispersion=.05))
        weights = dict(form=.7, bayesian=.3, dynamic=0, bivariate=0, negative_binomial=0)
        self.state["rounds"]["a"] = seal(dict(fitted_at=stamp, weights=weights))
        self.state["players"][MONTH] = seal(dict(fitted_at=stamp, rates=rates()))
        self.row = dict(match_id=7, home_team="A", away_team="B", gameweek=3,
                        kickoff_at=(NOW + timedelta(minutes=45)).isoformat(), schedule_status="scheduled",
                        status="pending", odds_observed_at=NOW.isoformat(), B365A=3, B365H=2, B365D=4)

    def issue(self, stage="early"):
        with patch.object(cycle, "now", return_value=NOW):
            return cycle.lock(self.state, self.row, stage, dict.fromkeys(INPUTS, .1), MONTH, "a",
                              NOW.isoformat(), NOW, {"A": list(range(11)), "B": list(range(11, 22))})

    def test_distinct_locks_and_matched_metrics(self):
        for stage in ("early", "projected", "reported"):
            self.assertTrue(self.issue(stage))
            self.assertFalse(self.issue(stage))
        self.assertEqual(settled(self.state, [self.row])[1]["pending"], 3)
        self.row.update(status="completed", home_goals=1, away_goals=0,
                        result_observed_at=(NOW + timedelta(hours=4)).isoformat())
        board = leaderboard(self.state, [self.row], {7: {"joint_objective": 2}})
        for name in ("reported", "projected", "form", "ensemble", "conditional", "early_market"):
            self.assertEqual(board["matched_to_production"][name]["candidate"]["n"], 1)
        self.row["kickoff_at"] = (NOW + timedelta(days=1)).isoformat()
        self.assertEqual(settled(self.state, [self.row])[1]["changed"], 3)

    def test_invalid_lock_or_mutated_version_fails_closed(self):
        self.issue()
        entry = next(iter(self.state["forecasts"].values()))
        entry["issued"] = self.row["kickoff_at"]
        with self.assertRaisesRegex(ValueError, "changed"):
            settled(self.state, [self.row])
        entry.pop("checksum")
        self.state["forecasts"]["2026/27:7:early"] = seal(entry)
        with self.assertRaisesRegex(ValueError, "timing"):
            settled(self.state, [self.row])
        self.state["rounds"]["a"]["weights"]["form"] = .1
        with self.assertRaisesRegex(ValueError, "changed"):
            settled(self.state, [self.row])

    def test_closed_round_requires_all_results(self):
        rows = [dict(gameweek=2, status="completed"), dict(gameweek=1, status="pending"),
                dict(gameweek=1, status="completed")]
        self.assertEqual(cycle.closed_rounds(rows), [2])
        rows[1]["status"] = "completed"
        self.assertEqual(cycle.closed_rounds(rows), [1, 2])

    def test_deterioration_is_advisory(self):
        first = [{"joint_objective": 1.8}] * 20
        self.assertEqual(monitor(first)["status"], "insufficient_history")
        self.assertEqual(monitor(first + [{"joint_objective": 2.0}] * 20)["status"], "review")

    def test_unapproved_manifest_blocked(self):
        with TemporaryDirectory() as folder:
            models = Path(folder) / "models"
            (models / "bin").mkdir(parents=True)
            (models / "approved_version.txt").write_text("other")
            (models / "bin/manifest.json").write_text(json.dumps({"model_version": "candidate"}))
            with self.assertRaisesRegex(ValueError, "Manual approval"):
                check(Path(folder))
