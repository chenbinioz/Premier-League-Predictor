"""Adjust score probabilities within each result, leaving away/draw/home totals fixed."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from scripts import goal_models as goals
from scripts.boost_ensemble import reconcile
from scripts import joint_scores

TOTAL = goals.HOME + goals.AWAY
PRIOR_MATCHES = 100
VERSION = "season-goals-v1"


def season_factor(historical_mean, matches, goals_scored):
    """Shrink the current scoring rate toward the previous seasons' league average."""
    n, y = np.asarray(matches), np.asarray(goals_scored)
    if (not np.isfinite(historical_mean) or historical_mean <= 0 or not np.isfinite(n).all()
            or not np.isfinite(y).all() or (n < 0).any() or (y < 0).any() or ((n == 0) & (y > 0)).any()):
        raise ValueError("Invalid league scoring history")
    return (PRIOR_MATCHES + y / historical_mean) / (PRIOR_MATCHES + n)


def tail_factor(historical_rate, matches, high_scoring):
    """Estimate the change in odds of four or more goals, using the same prior sample size."""
    n, high = np.asarray(matches), np.asarray(high_scoring)
    if (not 0 < historical_rate < 1 or not np.isfinite(n).all() or not np.isfinite(high).all()
            or (high < 0).any() or (high > n).any()):
        raise ValueError("Invalid four-goal history")
    rate = (PRIOR_MATCHES * historical_rate + high) / (PRIOR_MATCHES + n)
    return (rate / (1 - rate)) / (historical_rate / (1 - historical_rate))


def available_results(train, test):
    """Count only results available before each cutoff, resetting at season boundaries."""
    if (train.empty or test.Season.nunique() != 1 or train.Season.max() >= test.Season.min()
            or pd.to_datetime(train.result_available_utc, utc=True).max() >=
            pd.to_datetime(test.cutoff_utc, utc=True).min()):
        raise ValueError("Expected strictly earlier training seasons")
    available = pd.to_datetime(test.result_available_utc, utc=True)
    cutoffs = pd.to_datetime(test.cutoff_utc, utc=True)
    if available.isna().any() or cutoffs.isna().any() or (available <= cutoffs).any():
        raise ValueError("Invalid result availability")
    order = np.argsort(available.to_numpy())
    count = available.iloc[order].searchsorted(cutoffs, side="left")
    return order, count


def historical_factors(train, test):
    order, count = available_results(train, test)
    totals = (test.FTHG + test.FTAG).to_numpy()[order]
    scored = np.r_[0, totals.cumsum()][count]
    high = np.r_[0, (totals >= 4).cumsum()][count]
    history = train.FTHG + train.FTAG
    return season_factor(history.mean(), count, scored), tail_factor((history >= 4).mean(), count, high)


def adjust(grids, factors, outcomes=None, *, tail_only=False):
    """Tilt by total goals or by a four-goal indicator, then restore the result probabilities."""
    grids = np.asarray(grids, dtype=float)
    factors = np.broadcast_to(np.asarray(factors, dtype=float), (len(grids),))
    if (grids.shape != (len(grids), *TOTAL.shape) or not np.isfinite(grids).all()
            or (grids < 0).any() or not np.allclose(grids.sum(axis=(1, 2)), 1)
            or not np.isfinite(factors).all() or (factors <= 0).any()):
        raise ValueError("Invalid calibration inputs")
    exponent = (TOTAL >= 4) if tail_only else TOTAL
    tilted = grids * factors[:, None, None] ** exponent
    if not np.isfinite(tilted).all() or any((tilted[:, goals.RESULT == i].sum(axis=1) <= 0).any()
                                            for i in range(3)):
        raise ValueError("Missing score mass for a result")
    if outcomes is None:
        outcomes = [goals.outcome_probs(g) for g in grids]
    return reconcile(tilted, outcomes)


def fit_shape(grids, actual):
    """Fit comparison methods on earlier out-of-season forecasts only."""
    home, away = actual.T
    rows = np.arange(len(grids))
    outcomes = np.array([goals.outcome_probs(g) for g in grids])

    def loss(power):
        calibrated = reconcile(grids ** power, outcomes)
        return -np.log(calibrated[rows, home, away]).mean()

    fit = minimize_scalar(loss, bounds=(.5, 1.5), method="bounded")
    if not fit.success:
        raise ValueError(fit.message)
    # Regularise individual score ratios toward one. The remaining tail keeps its shape.
    counts = np.zeros_like(TOTAL)
    np.add.at(counts, (home, away), 1)
    ratios = (counts + 100) / (grids.sum(axis=0) + 100)
    ratios[TOTAL > 5] = 1
    return fit.x, ratios


def live_history(train, fixtures, cutoff):
    """Seal the league totals that were observable when a forecast was made."""
    if not (pd.to_datetime(train.result_available_utc, utc=True) < cutoff).all():
        raise ValueError("Calibration training overlaps cutoff")
    completed = [r for r in fixtures if r["status"] == "completed"]
    observed = [pd.Timestamp(r["result_observed_at"]) for r in completed]
    if any(pd.isna(t) or t.tzinfo is None or t >= cutoff for t in observed):
        raise ValueError("Calibration result unavailable before cutoff")
    totals = [r["home_goals"] + r["away_goals"] for r in completed]
    current = joint_scores.counts(
        np.array([r["home_goals"] for r in completed], dtype=int),
        np.array([r["away_goals"] for r in completed], dtype=int),
    ).sum(axis=0)
    history = train.FTHG + train.FTAG
    return dict(version=VERSION, prior=PRIOR_MATCHES, historical_mean=float(history.mean()),
                historical_high=float((history >= 4).mean()), matches=len(totals),
                goals=sum(totals), high=sum(t >= 4 for t in totals),
                joint=joint_scores.history(train, current),
                latest_result=max(observed).isoformat() if observed else None)


def live(history, form, blend=None):
    if history["version"] != VERSION or history["prior"] != PRIOR_MATCHES:
        raise ValueError("Unknown score calibration version")
    scale = season_factor(history["historical_mean"], history["matches"], history["goals"])
    tail = tail_factor(history["historical_high"], history["matches"], history["high"])
    grids = dict(score_form=form, score_season=adjust([form], scale)[0],
                 score_tail=adjust([form], tail, tail_only=True)[0])
    # Records sealed before the joint trials must replay their original models only.
    if "joint" in history:
        if np.sum(history["joint"]["current"]) != history["matches"]:
            raise ValueError("Joint score history disagrees with completed matches")
        joint = joint_scores.candidates(form[None], grids["score_season"][None], history["joint"])
        grids.update({"score_" + name: grid[0] for name, grid in joint.items()})
    if blend is not None:
        grids.update({"score_blend_" + key.removeprefix("score_"): reconcile(grid[None], [blend])[0]
                      for key, grid in grids.items()})
    return grids


EVENTS = {f"{h}-{a}": (goals.HOME == h) & (goals.AWAY == a)
          for h in range(5) for a in range(5)}
EVENTS.update({"4+": TOTAL >= 4, "5+": TOTAL >= 5, "0 or 1": TOTAL <= 1})
EVENTS.update(joint_scores.EVENTS)


def diagnostics(grids, home, away):
    top = grids.reshape(len(grids), -1).argmax(axis=1)
    result = {}
    for name, mask in EVENTS.items():
        p, observed = grids[:, mask].sum(axis=1), mask[home, away]
        picks = mask.ravel()[top]
        result[name] = dict(expected=float(p.sum()), actual=int(observed.sum()),
                            first_picks=int(picks.sum()), correct_picks=int((picks & observed).sum()),
                            brier=float(np.square(p - observed).mean()))
    return result


def reliability(probability, occurred, boundaries):
    """Report fixed bands, including their sample sizes to make sparse bins visible."""
    groups = np.digitize(probability, boundaries)
    result = []
    limits = [0, *boundaries, 1]
    for i in np.unique(groups):
        selected = groups == i
        result.append(dict(low=limits[i], high=limits[i+1], n=int(selected.sum()),
                           forecast=float(probability[selected].mean()), actual=float(occurred[selected].mean())))
    return result
