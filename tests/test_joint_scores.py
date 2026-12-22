from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import forecast_cycle as cycle, form_specialists, goal_models as goals
from scripts import joint_scores as joint, score_calibration as cal
from scripts.backtest_joint_scores import historical_counts
from scripts.trial_evaluation import leaderboard, seal
from scripts.trial_models import distributions


class JointScoreTests(unittest.TestCase):
    def setUp(self):
        self.base = goals.grid_for([1.6, 1.2])
        self.train = pd.DataFrame(dict(Season=["2025/26"] * 3, FTHG=[2, 0, 1], FTAG=[2, 1, 0],
                                       result_available_utc=["2026-05-01T12:00:00Z"] * 3))

    def test_counts_and_events_handle_nil_draws_and_high_scores(self):
        h = np.array([0, 2, 3, 5, 0, 1])
        a = np.array([0, 2, 3, 2, 1, 0])
        totals = joint.counts(h, a).sum(axis=0)
        np.testing.assert_array_equal(totals, [[1, 0, 0], [1, 0, 2], [1, 0, 1]])
        events = cal.diagnostics(np.stack([self.base] * len(h)), h, a)
        self.assertEqual([events[k]["actual"] for k in joint.EVENTS], [3, 2, 2, 2, 3])
        self.assertAlmostEqual(events["both_score"]["expected"] + events["home_clean"]["expected"]
                               + events["away_clean"]["expected"] - events["0-0"]["expected"], len(h))

    def test_training_increases_high_draws_without_changing_result_mass(self):
        batch = np.stack([self.base] * 30)
        for context in (False, True):
            fit = joint.fit(batch, np.full((30, 2), 2), context=context)
            grid = joint.apply([self.base], json.loads(json.dumps(fit)))[0]
            self.assertGreater(grid[2, 2], self.base[2, 2])
            self.assertAlmostEqual(grid[2, 2] / grid[3, 3], self.base[2, 2] / self.base[3, 3])
            np.testing.assert_allclose(goals.outcome_probs(grid), goals.outcome_probs(self.base))
            self.assertTrue((grid > 0).all())

    def test_prior_and_carry_boundaries(self):
        previous = np.ones((3, 3))
        empty = np.zeros_like(previous)
        np.testing.assert_allclose(joint.carry_forward(empty, previous), previous)
        current = np.zeros_like(previous)
        current[1, 2] = 9
        np.testing.assert_allclose(joint.carry_forward(current, previous), current)
        np.testing.assert_allclose(joint.adapt([self.base], previous, empty)[0], self.base)
        grid = joint.adapt([self.base], previous, current, separate=True)[0]
        wins = goals.RESULT != 1
        np.testing.assert_allclose(grid[wins], self.base[wins])
        self.assertGreater(grid[2, 2], self.base[2, 2])
        with self.assertRaises(ValueError):
            joint.adapt([self.base], previous, -current)
        with self.assertRaises(ValueError):
            joint.masses([np.eye(13) / 13])

    def test_time_order_and_live_parity(self):
        test = pd.DataFrame(dict(Season=["2026/27"] * 3, FTHG=[1, 4, 0], FTAG=[1, 2, 2],
                                 cutoff_utc=["2026-08-03T12:00:00Z", "2026-08-01T12:00:00Z",
                                             "2026-08-02T12:00:00Z"],
                                 result_available_utc=["2026-08-04T18:00:00Z", "2026-08-02T12:00:00Z",
                                                       "2026-08-03T18:00:00Z"]))
        observed = historical_counts(self.train, test)
        np.testing.assert_array_equal(observed.sum(axis=(1, 2)), [1, 0, 0])
        changed = test.copy()
        changed.loc[[0, 2], "FTHG"] = 7
        np.testing.assert_array_equal(historical_counts(self.train, changed), observed)
        league = joint.history(self.train, observed)
        form = np.stack([self.base] * 3)
        season = cal.adjust(form, cal.historical_factors(self.train, test)[0])
        expected = joint.candidates(form, season, league)
        earlier = dict(status="completed", home_goals=4, away_goals=2,
                       result_observed_at=test.result_available_utc.iloc[1])
        snapshot = cal.live_history(self.train, [earlier], pd.Timestamp(test.cutoff_utc.iloc[0]))
        live = cal.live(json.loads(json.dumps(snapshot)), self.base)
        for name, grids in expected.items():
            np.testing.assert_allclose(live["score_" + name], grids[0])
            np.testing.assert_allclose(goals.outcome_probs(grids[0]), goals.outcome_probs(self.base))

    def test_replay_and_settlement_with_approved_probabilities(self):
        now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
        stamp = (now - timedelta(hours=1)).isoformat()
        state = {k: {} for k in cycle.EMPTY}
        ref = form_specialists.VERSION
        params = [dict(intercept=float(np.log(rate)), coefficients={}) for rate in (1.6, 1.2)]
        state["specialists"] = {ref: seal(dict(version=ref, fitted_at=stamp, form=params))}
        row = dict(match_id=4, home_team="A", away_team="B", status="pending",
                   kickoff_at=(now + timedelta(hours=3)).isoformat(), schedule_status="scheduled")
        history = cal.live_history(self.train, [row], now)
        history["production"] = dict(locked_at=stamp, probabilities=[.2, .25, .55], version="test")
        with patch.object(cycle, "now", return_value=now):
            cycle.lock(state, row, "score", {}, "2026-12", None, stamp, now, calibration=history)
        state = json.loads(json.dumps(state))
        record = next(iter(state["forecasts"].values()))
        grids = distributions(state, record)
        for name in ("separate", "carry", "mixed"):
            np.testing.assert_allclose(goals.outcome_probs(grids["score_blend_" + name]), [.2, .25, .55])
        row.update(status="completed", home_goals=2, away_goals=2,
                   result_observed_at=(now + timedelta(hours=6)).isoformat())
        board = leaderboard(state, [row], {})
        self.assertEqual(board["score_calibration"]["score_mixed"]["high_draw"]["actual"], 1)
        self.assertEqual(len(board["matched_to_season"]), 6)
        for pair in board["matched_to_season"].values():
            self.assertAlmostEqual(pair["candidate"]["outcome_loss"], pair["season"]["outcome_loss"])
