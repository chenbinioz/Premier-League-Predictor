import unittest

import numpy as np
import pandas as pd

from scripts import advanced_goals as advanced, goal_models as goals
from scripts.backtest_advanced import reweight_grid
from scripts.backtest_models import replay


class AdvancedGoalsTests(unittest.TestCase):
    def setUp(self):
        self.rates = np.array([[1.4, .9], [.8, 1.7]])

    def test_poisson_limits_and_axis_order(self):
        expected = np.stack([goals.grid_for(pair) for pair in self.rates])
        np.testing.assert_allclose(advanced.bivariate(self.rates, 0), expected)
        np.testing.assert_allclose(advanced.negative_binomial(self.rates, 0), expected)
        for grid in (advanced.bivariate(self.rates, .2)[0],
                     advanced.negative_binomial(self.rates, .1)[0]):
            self.assertTrue((grid > 0).all())
            self.assertAlmostEqual(grid.sum(), 1.)
            self.assertGreater((goals.HOME * grid).sum(), (goals.AWAY * grid).sum())

    def test_shared_goals_preserve_means_and_create_covariance(self):
        grid = advanced.bivariate(self.rates, .25)[0]
        h = (goals.HOME * grid).sum()
        a = (goals.AWAY * grid).sum()
        np.testing.assert_allclose([h, a], self.rates[0], atol=1e-5)
        self.assertAlmostEqual((goals.HOME * goals.AWAY * grid).sum() - h * a, .25 * .9, places=5)

    def test_overdispersion_increases_variance(self):
        grid = advanced.negative_binomial(self.rates, .2)[0]
        self.assertGreater(((goals.HOME - 1.4) ** 2 * grid).sum(), 1.4)
        with self.assertRaises(ValueError):
            advanced.negative_binomial(self.rates, -.01)

    def test_bayesian_posterior_waits_for_result(self):
        raw = pd.DataFrame([
            dict(Date="2025-08-16", Time="16:00", HomeTeam="Arsenal", AwayTeam="Chelsea", FTHG=4, FTAG=0),
            dict(Date="2025-08-17", Time="17:00", HomeTeam="Arsenal", AwayTeam="Everton", FTHG=0, FTAG=2)
        ]).assign(Season="2025/26")
        early = replay(raw, 24, 3, engine_factory=advanced.BayesianEngine)
        late = replay(raw, 20, 3, engine_factory=advanced.BayesianEngine)
        self.assertEqual(early.home_log_mean.iloc[0], early.home_log_mean.iloc[1])
        self.assertGreater(late.home_log_mean.iloc[1], early.home_log_mean.iloc[1])
        self.assertLess(late.home_log_var.iloc[1], early.home_log_var.iloc[1])
        np.testing.assert_allclose(advanced.bayesian(late).sum(axis=(1, 2)), 1.)

    def test_weights_score_both_tasks_and_market_preserves_conditionals(self):
        base = advanced.negative_binomial(self.rates, 0)
        grids = dict.fromkeys(advanced.MODELS, base)
        grids["dynamic"] = advanced.bivariate(self.rates, .5)
        actual = np.array([[0, 0], [0, 0]])
        p = advanced.evidence(grids, actual)
        np.testing.assert_allclose(p[:, 0], [*base[:, 0, 0], *np.trace(base, axis1=1, axis2=2)])
        weights = advanced.fit_weights([p])
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertGreater(weights[advanced.MODELS.index("dynamic")], .99)
        grid = advanced.blend(grids, weights)[0]
        quote = [.2, .3, .5]
        adjusted = reweight_grid(grid, quote)
        np.testing.assert_allclose(goals.outcome_probs(adjusted), quote)
        self.assertAlmostEqual(adjusted[1, 0] / adjusted[2, 0], grid[1, 0] / grid[2, 0])

    def test_reweighting_keeps_baseline_outcomes_and_conditional_gain(self):
        form = advanced.negative_binomial(self.rates, 0)[0]
        ensemble = advanced.bivariate(self.rates, .2)[0]
        adjusted = reweight_grid(ensemble, goals.outcome_probs(form))
        original = goals.metrics(form, 1, 1)
        mixed = goals.metrics(ensemble, 1, 1)
        result = goals.metrics(adjusted, 1, 1)
        self.assertAlmostEqual(result["outcome_loss"], original["outcome_loss"])
        self.assertAlmostEqual(result["score_loss"] - result["outcome_loss"],
                               mixed["score_loss"] - mixed["outcome_loss"])
