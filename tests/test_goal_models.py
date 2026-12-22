from datetime import datetime, timedelta, timezone
import unittest

import numpy as np
import pandas as pd

from scripts import goal_models as goals
from scripts import shadow_forecasts as shadow
from scripts.backtest_goals import fold


class GoalTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 18, tzinfo=timezone.utc)
        self.quote = dict(B365H=2., B365D=4., B365A=4., odds_observed_at=self.now.isoformat())
        self.train = pd.DataFrame({key: np.arange(8) for key in goals.COLUMNS})
        self.train["Season"] = ["2023/24"] * 4 + ["2024/25"] * 4
        self.train["FTHG"] = [1, 2, 0, 3] * 2
        self.train["FTAG"] = [0, 1, 2, 1] * 2

    def test_score_and_outcome_consistency(self):
        grid = goals.grid_for([2., 1.], [.15, .25, .60])
        self.assertAlmostEqual(grid.sum(), 1)
        self.assertAlmostEqual(np.tril(grid, -1).sum(), .60)
        self.assertAlmostEqual(np.trace(grid), .25)
        self.assertAlmostEqual(np.triu(grid, 1).sum(), .15)
        values = goals.metrics(grid, 2, 1)
        self.assertAlmostEqual(values["outcome_loss"], -np.log(.60))
        self.assertAlmostEqual(values["score_loss"], -np.log(grid[2, 1]))
        self.assertAlmostEqual(values["joint_objective"], -np.log(.60 * grid[2, 1]) / 2)

    def test_missing_stale_or_future_odds(self):
        self.assertIsNone(goals.live_market({}, self.now))
        for hours in (-25, 1):
            when = (self.now + timedelta(hours=hours)).isoformat()
            self.assertIsNone(goals.live_market(dict(self.quote, odds_observed_at=when), self.now))
        self.assertIsNone(goals.live_market(dict(self.quote, B365H=1.), self.now))

    def test_shadow_evaluation_uses_only_locked_quote(self):
        models = goals.fit_rates(self.train)
        record = goals.snapshot(models, self.train.iloc[-1].to_dict(), self.quote, self.now)
        kickoff = (self.now + timedelta(hours=4)).isoformat()
        row = dict(home_team="A", away_team="B", match_id=1, kickoff_at=kickoff,
                   status="completed", home_goals=1, away_goals=0, B365H=10.)
        pair = dict(**row, trial=shadow.TRIAL, feature_contract=shadow.CONTRACT,
                    issued_at=self.now.isoformat(), information_cutoff=self.now.isoformat(),
                    state_observed_at=self.now.isoformat(), goals=record,
                    probabilities={key: dict(home=.5, draw=.25, away=.25) for key in shadow.FEATURES})
        ledger = {f"{shadow.SEASON}:1": pair}
        scores = shadow.evaluate(ledger, [row])["goal_scores"]
        self.assertAlmostEqual(scores["market"]["outcome_loss"], -np.log(.5))
        self.assertEqual(scores["independent"], scores["independent_matched"])
        record["rates"][0] += 1
        result = shadow.evaluate(ledger, [row])
        self.assertEqual(result["excluded_invalid_goals"], 1)
        self.assertEqual(result["scored"], 1)

    def test_held_out_labels_do_not_affect_predicted_rates(self):
        test = self.train.iloc[:1].assign(Date="2025-09-01", Season="2025/26", HomeTeam="A",
                                          AwayTeam="B", cutoff_utc="2025-08-31T15:00:00Z",
                                          kickoff_estimated=False, B365A=None, B365D=None, B365H=None)
        before = list(fold(self.train, test))
        after = list(fold(self.train, test.assign(FTHG=4, FTAG=3)))
        self.assertEqual(len(before), 4)
        for a, b in zip(before, after):
            for key in ("home_rate", "away_rate", *goals.OUTCOMES):
                self.assertEqual(a[key], b[key])
