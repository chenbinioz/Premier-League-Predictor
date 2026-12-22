"""Joint goal distributions for the rolling EPL comparison."""
from math import log

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from scipy.stats import nbinom, poisson

from scripts import goal_models as goals
from scripts.backtest_challengers import ChallengerEngine, DYNAMIC_FEATURES

COUNTS = np.arange(goals.MAX_GOALS + 1)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(16)
WEIGHTS /= WEIGHTS.sum()
MODELS = ("form", "bivariate", "negative_binomial", "dynamic", "bayesian")
PRIOR_VARIANCE = 0.25 ** 2


class BayesianEngine(ChallengerEngine):
    """Gaussian team effects with sequential moment matching under a Poisson likelihood."""

    def __init__(self):
        super().__init__()
        self.effects = {}

    def start_season(self, season, teams):
        if season != self.season:
            # Each team's attack and concession effects share a league-level prior.
            # Mean reversion restores uncertainty between seasons.
            self.effects = {
                team: [[.75 * mean, .75 ** 2 * var + (1 - .75 ** 2) * PRIOR_VARIANCE]
                       for mean, var in self.effects.get(team, [(0., PRIOR_VARIANCE)] * 2)]
                for team in teams
            }
        super().start_season(season, teams)

    def components(self, home, away):
        return ((log(1.55), self.effects[home][0], self.effects[away][1]),
                (log(1.25), self.effects[away][0], self.effects[home][1]))

    def challenger_features(self, home, away):
        result = super().challenger_features(home, away)
        for side, (base, attack, defence) in zip(("home", "away"), self.components(home, away)):
            result[f"{side}_log_mean"] = base + attack[0] + defence[0]
            result[f"{side}_log_var"] = attack[1] + defence[1]
        return result

    def observe(self, row):
        super().observe(row)
        for (base, attack, defence), y in zip(self.components(row["home_team"], row["away_team"]),
                                             (row["home_goals"], row["away_goals"])):
            mean = base + attack[0] + defence[0]
            var = attack[1] + defence[1]
            points = mean + np.sqrt(var) * NODES
            weights = softmax(np.log(WEIGHTS) + y * points - np.exp(points))
            posterior = weights @ points
            variance = weights @ (points - posterior) ** 2
            # Condition each effect on their sum, then retain marginal moments.
            for effect in (attack, defence):
                gain = effect[1] / var
                effect[0] += gain * (posterior - mean)
                effect[1] += gain ** 2 * (variance - var)


def normalize(grids):
    if not np.isfinite(grids).all() or (grids < 0).any():
        raise ValueError("Invalid score probabilities")
    total = grids.sum(axis=(1, 2), keepdims=True)
    if (total <= 0).any():
        raise ValueError("No probability inside the score grid")
    return grids / total


def independent(marginals):
    return normalize(marginals[:, 0, :, None] * marginals[:, 1, None, :])


def bayesian(frame):
    mean = frame[["home_log_mean", "away_log_mean"]].to_numpy()
    var = frame[["home_log_var", "away_log_var"]].to_numpy()
    rates = np.exp(mean[..., None] + np.sqrt(var[..., None]) * NODES)
    return independent(poisson.pmf(COUNTS[:, None], rates[:, :, None, :]) @ WEIGHTS)


def bivariate(rates, fraction):
    """Add a shared Poisson count while preserving both marginal means."""
    if not 0 <= fraction < 1:
        raise ValueError("Shared fraction outside [0, 1)")
    common = rates.min(axis=1) * fraction
    separate = poisson.pmf(COUNTS, (rates - common[:, None])[..., None])
    base = separate[:, 0, :, None] * separate[:, 1, None, :]
    grids = np.zeros_like(base)
    for k in COUNTS:
        size = len(COUNTS) - k
        grids[:, k:, k:] += base[:, :size, :size] * poisson.pmf(k, common)[:, None, None]
    return normalize(grids)


def negative_binomial(rates, alpha):
    if alpha < 0:
        raise ValueError("Negative dispersion")
    if alpha < 1e-6:
        return independent(poisson.pmf(COUNTS, rates[..., None]))
    return independent(nbinom.pmf(COUNTS, 1 / alpha, 1 / (1 + alpha * rates[..., None])))


def fit_shape(model, rates, actual, upper):
    """Fit one shape parameter by training likelihood, including the Poisson boundary."""
    def loss(value):
        grids = model(rates, value)
        return -np.log(grids[np.arange(len(actual)), actual[:, 0], actual[:, 1]]).mean()

    optimum = minimize_scalar(loss, bounds=(0., upper), method="bounded", options={"xatol": 1e-4})
    if not optimum.success:
        raise ValueError(optimum.message)
    return float(min((0., optimum.x, upper), key=loss))


def predict(train, test):
    baseline = goals.fit_rates(train)
    fitted = goals.predict_rates(baseline, train)
    rates = goals.predict_rates(baseline, test)
    actual = train[["FTHG", "FTAG"]].to_numpy(dtype=int)
    fraction = fit_shape(bivariate, fitted, actual, .8)
    alpha = fit_shape(negative_binomial, fitted, actual, 1.)
    dynamic = goals.fit_rates(train, goals.COLUMNS + DYNAMIC_FEATURES)
    adjusted = goals.predict_rates(dynamic, test)
    grids = {"form": negative_binomial(rates, 0),
             "bivariate": bivariate(rates, fraction),
             "negative_binomial": negative_binomial(rates, alpha),
             "dynamic": negative_binomial(adjusted, 0),
             "bayesian": bayesian(test)}
    return grids, {"shared_fraction": fraction, "dispersion": alpha}


def evidence(grids, actual):
    """Rows are observed score and outcome probabilities for each historical fixture."""
    home, away = actual.T
    outcome = goals.RESULT[home, away]
    mask = goals.RESULT == outcome[:, None, None]
    return np.column_stack([
        np.concatenate((grids[name][np.arange(len(home)), home, away],
                        (grids[name] * mask).sum(axis=(1, 2)))) for name in MODELS
    ])


def fit_weights(history):
    p = np.vstack(history)
    if p.shape[1] != len(MODELS) or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Invalid out-of-season probabilities")
    n = len(MODELS)

    def objective(w):
        mixed = p @ w
        return -np.log(mixed).mean(), -(p / mixed[:, None]).mean(axis=0)

    fit = minimize(objective, np.full(n, 1 / n), jac=True, method="SLSQP",
                   bounds=[(0., 1.)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-11})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x / fit.x.sum()


def blend(grids, weights):
    return normalize(sum(weight * grids[name] for name, weight in zip(MODELS, weights, strict=True)))
