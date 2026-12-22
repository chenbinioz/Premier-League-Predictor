from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import forecast_cycle as cycle, form_specialists, goal_models as goals, score_calibration as cal
from scripts.trial_evaluation import leaderboard, seal, settled
from scripts.trial_models import distributions


NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)


class ScoreCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.form = goals.grid_for([1.45, 1.2])
        self.train = pd.DataFrame(dict(Season=["2025/26"] * 2, FTHG=[2, 1], FTAG=[2, 1],
                                       result_available_utc=["2026-05-01T12:00:00Z"] * 2))

    def test_adjustment_preserves_outcome_mass_and_support(self):
        np.testing.assert_allclose(cal.adjust([self.form], 1)[0], self.form)
        for tail in (True, False):
            grid = cal.adjust([self.form], 1.3, tail_only=tail)[0]
            self.assertAlmostEqual(grid.sum(), 1)
            self.assertTrue((grid > 0).all())
            np.testing.assert_allclose(goals.outcome_probs(grid), goals.outcome_probs(self.form))
            self.assertGreater(grid[cal.TOTAL >= 4].sum(), self.form[cal.TOTAL >= 4].sum())
            ratio = grid[2, 2] / grid[1, 1] / (self.form[2, 2] / self.form[1, 1])
            self.assertAlmostEqual(ratio, 1.3 if tail else 1.3**2)

    def test_excludes_future_and_simultaneous_results_in_unsorted_rows(self):
        test = pd.DataFrame(dict(Season=["2026/27"] * 3, FTHG=[1, 4, 0], FTAG=[0, 2, 0],
                                 cutoff_utc=["2026-08-03T12:00:00Z", "2026-08-01T12:00:00Z",
                                             "2026-08-02T12:00:00Z"],
                                 result_available_utc=["2026-08-04T18:00:00Z", "2026-08-02T12:00:00Z",
                                                       "2026-08-03T18:00:00Z"]))
        scale, tail = cal.historical_factors(self.train, test)
        np.testing.assert_allclose(scale, [cal.season_factor(3, 1, 6), 1, 1])
        np.testing.assert_allclose(tail, [cal.tail_factor(.5, 1, 1), 1, 1])
        changed = test.copy()
        changed.loc[[0, 2], "FTHG"] = 9
        np.testing.assert_allclose(cal.historical_factors(self.train, changed), (scale, tail))
        with self.assertRaises(ValueError):
            cal.historical_factors(self.train.assign(Season="2026/27"), test)

    def test_bad_inputs_rejected(self):
        for bad in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                cal.adjust([self.form], bad)
        with self.assertRaises(ValueError):
            cal.adjust([np.eye(13) / 13], 1)
        with self.assertRaises(ValueError):
            cal.tail_factor(.2, 10, 11)
        with self.assertRaises(ValueError):
            cal.live_history(self.train, [dict(status="completed", result_observed_at=NOW.isoformat())], NOW)

    def test_expected_count_is_not_first_pick_count(self):
        events = cal.diagnostics(np.stack([self.form] * 2), np.array([2, 1]), np.array([2, 1]))
        self.assertEqual(events["1-1"]["first_picks"], 2)
        self.assertEqual(events["1-1"]["actual"], 1)
        self.assertAlmostEqual(events["1-1"]["expected"], 2 * self.form[1, 1])
        self.assertEqual(events["4+"]["actual"], 1)
        groups = cal.reliability(np.array([.1, .2, .3]), np.array([0, 0, 1]), [.2])
        self.assertEqual([g["n"] for g in groups], [1, 2])
        self.assertEqual(groups[1]["actual"], .5)

    def test_live_forecasts_replay_and_pair_with_matching_baseline(self):
        state = {k: {} for k in cycle.EMPTY}
        stamp = (NOW - timedelta(hours=1)).isoformat()
        ref = form_specialists.VERSION
        params = [dict(intercept=float(np.log(rate)), coefficients={}) for rate in (1.45, 1.2)]
        state["specialists"] = {ref: seal(dict(version=ref, fitted_at=stamp, form=params))}
        row = dict(match_id=7, home_team="A", away_team="B", status="pending",
                   kickoff_at=(NOW + timedelta(hours=3)).isoformat(), schedule_status="scheduled")
        earlier = dict(status="completed", result_observed_at=stamp, home_goals=4, away_goals=2)
        history = cal.live_history(self.train, [row, earlier], NOW)
        # Replay a legacy record from before joint scoring was introduced.
        history.pop("joint")
        self.assertEqual(len(cal.live(history, self.form)), 3)
        blend = [.35, .25, .4]
        history["production"] = dict(locked_at=stamp, probabilities=blend, version="test")
        with patch.object(cycle, "now", return_value=NOW):
            for expected in (True, False):
                self.assertEqual(cycle.lock(state, row, "score", {}, "2026-12", None, stamp, NOW,
                                            calibration=history), expected)
        state = json.loads(json.dumps(state))
        key, record = next(iter(state["forecasts"].items()))
        grids = distributions(state, record)
        self.assertEqual(len(grids), 6)
        np.testing.assert_allclose(grids["score_form"], self.form)
        for name, grid in grids.items():
            target = blend if "blend" in name else goals.outcome_probs(self.form)
            np.testing.assert_allclose(goals.outcome_probs(grid), target)
        row.update(status="completed", home_goals=2, away_goals=1,
                   result_observed_at=(NOW + timedelta(hours=6)).isoformat())
        board = leaderboard(state, [row], {7: {"joint_objective": 2}})
        summary = board["score_calibration"]["score_blend_form"]
        self.assertEqual(summary["2-1"]["actual"], 1)
        self.assertEqual(summary["1-0"]["actual"], 0)
        self.assertAlmostEqual(summary["2-2"]["expected"], grids["score_blend_form"][2, 2])
        paired = board["matched_to_form"]
        self.assertEqual(len(paired), 4)
        for group in paired.values():
            self.assertAlmostEqual(group["candidate"]["outcome_loss"], group["form"]["outcome_loss"])
        record.pop("checksum")
        record["calibration"]["production"]["locked_at"] = row["kickoff_at"]
        state["forecasts"][key] = seal(record)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            settled(state, [row])
