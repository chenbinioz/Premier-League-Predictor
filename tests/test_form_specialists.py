from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import form_specialists as models, goal_models as goals
from scripts.backtest_models import replay
from scripts.forecast_cycle import EMPTY, lock
from scripts.trial_evaluation import leaderboard, seal, settled
from scripts.trial_models import INPUTS, distributions, refit


class SpecialistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame(rng.normal(size=(120, len(models.INPUTS))), columns=models.INPUTS)
        frame.Elo_Diff *= 100
        frame.Expected_Match_xG += 3
        frame["FTHG"] = rng.poisson(1.5, len(frame))
        frame["FTAG"] = rng.poisson(1.2, len(frame))
        cls.frame = frame
        cls.params = models.fit(frame)

    def test_form_parity_and_reloaded_trial(self):
        grids = models.predict(self.params, self.frame.iloc[:3])
        params = json.loads(json.dumps(self.params, sort_keys=True))
        live = models.live(params, self.frame.iloc[0].to_dict(), "early")
        rates = goals.predict_rates(goals.fit_rates(self.frame), self.frame.iloc[:1])
        np.testing.assert_allclose(grids["form"][0], goals.grid_for(rates[0]))
        for name, grid in grids.items():
            self.assertTrue((grid >= 0).all())
            np.testing.assert_allclose(grid.sum(axis=(1, 2)), 1)
            np.testing.assert_allclose(live["early_" + name], grid[0])
        changed = self.frame.iloc[:3].assign(FTHG=7, FTAG=4, B365A=2)
        for name, grid in models.predict(params, changed).items():
            np.testing.assert_allclose(grid, grids[name])

    def test_draw_multiplier_and_total_share(self):
        params = dict(self.params, draw={"intercept": np.log(2), "coefficients": {}})
        grids = models.predict(params, self.frame.iloc[:1])
        a, d, h = goals.outcome_probs(grids["form"][0])
        a1, d1, h1 = goals.outcome_probs(grids["draws"][0])
        self.assertAlmostEqual(a1/h1, a/h)
        self.assertAlmostEqual(d1/(1-d1), 2*d/(1-d))
        form, totals = grids["form"][0], grids["totals"][0]
        self.assertAlmostEqual(form[1, 0]/form[0, 1], totals[1, 0]/totals[0, 1])

    def test_monthly_refit_accepts_old_and_new_forecasts(self):
        train = self.frame.head(12).assign(Dynamic_Home_Rate=1.5, Dynamic_Away_Rate=1.2)
        inputs = dict.fromkeys(INPUTS, .1)
        legacy = {k: v for k, v in inputs.items() if k not in models.LEVELS}
        fixture = dict(home_goals=2, away_goals=1)
        completed = [(dict(stage="early", inputs=x), fixture) for x in (legacy, inputs)]
        combined = refit(train, completed)
        self.assertEqual((combined["live"], combined["matches"]), (2, 14))
        inputs["home_log_mean"] = 5.
        self.assertEqual(combined["training_digest"], refit(train, completed)["training_digest"])

    def test_adjusted_levels_follow_result_cutoff(self):
        rows = [dict(Season="2025/26", Date=day, Time="15:00", HomeTeam="A", AwayTeam="B",
                     FTHG=1, FTAG=0, HS=19, AS=10, HST=9, AST=3) for day in ("01/09/2025", "02/09/2025")]
        late = replay(pd.DataFrame(rows), 24, 3)
        early = replay(pd.DataFrame(rows), 1, 3)
        for col in models.LEVELS:
            self.assertEqual(late.iloc[1][col], 0)
            self.assertNotEqual(early.iloc[1][col], 0)

    def test_new_bundles_preserve_legacy_locks_and_match_by_stage(self):
        now = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
        stamp = (now - timedelta(days=1)).isoformat()
        state = {k: {} for k in EMPTY}
        rates = [{"intercept": .1, "coefficients": {}}] * 2
        state["months"]["m"] = seal(dict(fitted_at=stamp, form=rates, dynamic=rates,
                                           fraction=.05, dispersion=.05))
        state["rounds"]["r"] = seal(dict(fitted_at=stamp, weights=dict(form=1, bayesian=0,
                                                bivariate=0, dynamic=0, negative_binomial=0)))
        state["players"]["m"] = seal(dict(fitted_at=stamp, rates=rates))
        row = dict(match_id=1, home_team="A", away_team="B", kickoff_at=(now + timedelta(hours=1)).isoformat(),
                   schedule_status="scheduled", status="completed", home_goals=1, away_goals=0,
                   result_observed_at=(now + timedelta(hours=4)).isoformat())
        xi = {"A": list(range(11)), "B": list(range(11, 22))}
        inputs = dict.fromkeys(INPUTS, .1)
        with patch("scripts.forecast_cycle.now", return_value=now):
            lock(state, row, "projected", inputs, "m", None, now.isoformat(), now, xi)
            old = next(iter(state["forecasts"].values()))
            state["specialists"] = {models.VERSION: seal(dict(self.params, fitted_at=stamp))}
            self.assertEqual(set(distributions(state, old)), {"projected"})
            for stage in ("early", "reported"):
                lock(state, row, stage, inputs, "m", "r", now.isoformat(), now, xi)
        restored = json.loads(json.dumps(state, sort_keys=True))
        board = leaderboard(restored, [row], {})
        self.assertEqual(set(board["matched_to_form"]),
                         {"early_totals", "early_levels", "early_draws", "reported_blend"})
        self.assertEqual(board["matched_to_form"]["reported_blend"]["form"]["n"], 1)
        restored["specialists"][models.VERSION]["matches"] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            settled(restored, [row])
