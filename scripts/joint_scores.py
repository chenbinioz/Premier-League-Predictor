"""Calibrate the lower team score conditional on the match result."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from scripts import goal_models as goals

VERSION = "joint-scores-v1"
LOWER = np.minimum(np.minimum(goals.HOME, goals.AWAY), 2)
GROUP = 3 * goals.RESULT + LOWER
EVENTS = {
    "both_score": LOWER >= 1,
    "home_clean": goals.AWAY == 0,
    "away_clean": goals.HOME == 0,
    "high_draw": (goals.RESULT == 1) & (LOWER == 2),
    "both_two": LOWER == 2,
}
PENALTY = 50.


def masses(grids):
    """For each fixture, return a 3 by 3 table of result and lower team score."""
    grids = np.asarray(grids, dtype=float)
    if (grids.ndim != 3 or grids.shape[1:] != GROUP.shape or not np.isfinite(grids).all()
            or (grids < 0).any() or not np.allclose(grids.sum(axis=(1, 2)), 1, rtol=0, atol=1e-8)):
        raise ValueError("Expected normalized score grids")
    totals = np.stack([grids[:, GROUP == i].sum(axis=1) for i in range(9)], axis=1)
    if (totals <= 0).any():
        raise ValueError("All nine score groups require positive probability")
    return totals.reshape(len(grids), 3, 3)


def fit(grids, actual, *, context=False):
    """Penalised multinomial regression with the existing conditional probabilities as offsets."""
    table = masses(grids)
    actual = np.asarray(actual)
    if (actual.shape != (len(table), 2) or not len(table) or not np.issubdtype(actual.dtype, np.integer)
            or (actual < 0).any() or (actual > goals.MAX_GOALS).any()):
        raise ValueError("Invalid calibration labels")
    h, a = actual.T
    rows = np.arange(len(table))
    outcome, lower = goals.RESULT[h, a], LOWER[h, a]
    offsets = np.log(table[rows, outcome])
    offsets -= offsets.mean(axis=1, keepdims=True)
    target = np.eye(3)[lower]

    def objective(beta):
        logits = offsets + beta[:9].reshape(3, 3)[outcome]
        if context:
            # A shared slope lets confidence vary with the fixture's existing conditional odds.
            logits += beta[9] * offsets
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        error = np.exp(logp) - target
        gradient = np.zeros_like(beta)
        np.add.at(gradient[:9].reshape(3, 3), outcome, error)
        if context:
            gradient[9] = (offsets * error).sum()
        return (-logp[rows, lower].sum() + PENALTY * (beta @ beta) / 2,
                gradient + PENALTY * beta)

    result = minimize(objective, np.zeros(10 if context else 9), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return dict(version=VERSION, n=len(table), offsets=result.x[:9].reshape(3, 3).tolist(),
                slope=float(result.x[9]) if context else 0.)


def apply(grids, params):
    """Preserve result totals and ratios between scores within each group."""
    table = masses(grids)
    offsets = np.asarray(params["offsets"], dtype=float)
    slope = params["slope"]
    if (params["version"] != VERSION or offsets.shape != (3, 3)
            or not np.isfinite(offsets).all() or not np.isfinite(slope)):
        raise ValueError("Invalid joint score parameters")
    adjusted = softmax((1 + slope) * np.log(table) + offsets, axis=2)
    ratio = adjusted * table.sum(axis=2, keepdims=True) / table
    return np.asarray(grids) * ratio[:, goals.RESULT, LOWER]


PRIOR = 100


def counts(home, away):
    """Counts by match result and lower score, with two or more goals grouped."""
    home, away = np.asarray(home), np.asarray(away)
    if (home.shape != away.shape or home.ndim != 1 or (home < 0).any() or (away < 0).any()
            or not np.issubdtype(home.dtype, np.integer) or not np.issubdtype(away.dtype, np.integer)):
        raise ValueError("Invalid goals for joint calibration")
    home, away = home.astype(int), away.astype(int)
    group = 3 * (1 + np.sign(home - away)) + np.minimum(np.minimum(home, away), 2)
    return np.eye(9, dtype=int)[group].reshape(-1, 3, 3)


def carry_forward(current, previous):
    """Fade the previous season's counts as the current season fills up."""
    previous = np.asarray(previous, dtype=float)
    if previous.shape != (3, 3) or (previous < 0).any() or not 0 < previous.sum() < np.inf:
        raise ValueError("Invalid previous season")
    weight = np.maximum(0, 1 - np.sum(current, axis=(-2, -1), keepdims=True) / previous.sum())
    return current + weight * previous


def adapt(grids, prior_counts, season_counts, *, separate=False):
    """Adjust from the current season using either shared or result-specific frequencies."""
    original = masses(grids)
    prior = np.asarray(prior_counts, dtype=float)
    current = np.asarray(season_counts, dtype=float)
    if (prior.shape != (3, 3) or current.shape not in ((3, 3), original.shape)
            or not np.isfinite(prior).all() or not np.isfinite(current).all()
            or (prior < 0).any() or (current < 0).any()):
        raise ValueError("Invalid joint scoring counts")
    if not separate:
        prior = prior.sum(axis=-2, keepdims=True)
        current = current.sum(axis=-2, keepdims=True)
    # Half a count per category avoids zero prior mass in sparse seasons.
    reference = (prior + .5) / (prior.sum(axis=-1, keepdims=True) + 1.5)
    # The posterior/reference ratio is proportional to these weights within a result.
    weighted = original * (1 + current / (PRIOR * reference))
    ratio = (weighted / weighted.sum(axis=2, keepdims=True)) * original.sum(axis=2, keepdims=True) / original
    return np.asarray(grids) * ratio[:, goals.RESULT, LOWER]


def history(train, current):
    """Freeze the league counts used by a trial. The caller checks result availability."""
    last = train[train.Season == train.Season.max()]

    def totals(rows):
        return counts(rows.FTHG.to_numpy(), rows.FTAG.to_numpy()).sum(axis=0).tolist()

    return dict(version=VERSION, prior=PRIOR, historical=totals(train), previous=totals(last),
                current=np.asarray(current).tolist())


def candidates(form, season, history):
    """Identical transformations for a batch of historical fixtures or one pre-match lock."""
    if history["version"] != VERSION or history["prior"] != PRIOR:
        raise ValueError("Unknown joint scoring model")
    prior = history["historical"]
    current = np.asarray(history["current"])
    extended = carry_forward(current, history["previous"])
    carry = adapt(form, prior, extended, separate=True)
    return dict(separate=adapt(form, prior, current, separate=True),
                carry=carry, mixed=.5 * (season + carry))
