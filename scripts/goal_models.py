"""Independent Poisson rates and optional bookmaker outcome probabilities."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models.neural_dixon_coles import predict_scoreline_grid
from src.features.prematch import normalized_market

COLUMNS = ["Elo_Diff", "Expected_Match_xG", "Adjusted_Attack_Diff_10", "Adjusted_Defense_Diff_10"]
OUTCOMES = ("away", "draw", "home")
VERSION = "elo-form-poisson-v1"
MAX_GOALS = 12
HOME, AWAY = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))
RESULT = 1 + np.sign(HOME - AWAY)


def fit_rates(train, columns=COLUMNS):
    return [make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1)).fit(train[columns], train[y])
            for y in ("FTHG", "FTAG")]


def predict_rates(models, frame):
    return np.column_stack([m.predict(frame[m.feature_names_in_]) for m in models])


def outcome_probs(grid):
    return np.bincount(RESULT.ravel(), weights=grid.ravel(), minlength=3)


def grid_for(rates, market=None):
    grid = predict_scoreline_grid(*rates, 0.0, max_goals=MAX_GOALS)
    if market is not None:
        # Preserve the conditional distribution of scores within each outcome.
        target = np.asarray(market, dtype=float)
        if (target.shape != (3,) or not np.isfinite(target).all() or (target <= 0).any()
                or not np.isclose(target.sum(), 1, rtol=1e-9, atol=0)):
            raise ValueError("Expected normalized away/draw/home probabilities")
        grid *= (target / outcome_probs(grid))[RESULT]
    return grid


def live_market(row, cutoff):
    try:
        observed = datetime.fromisoformat(row["odds_observed_at"])
        if not cutoff - timedelta(hours=24) <= observed <= cutoff:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return normalized_market([row.get(k) for k in ("B365A", "B365D", "B365H")])


def top_scores(grid, count=3):
    return [dict(score=f"{HOME.flat[i]}-{AWAY.flat[i]}", probability=float(grid.flat[i]))
            for i in np.argsort(-grid.ravel(), kind="stable")[:count]]


def snapshot(models, inputs, row, cutoff):
    rates = predict_rates(models, pd.DataFrame([inputs]))[0].tolist()
    market = live_market(row, cutoff)
    record = {"version": VERSION, "rates": rates}
    for name, target in (("independent", None), ("market", market)):
        if name == "market" and target is None:
            continue
        grid = grid_for(rates, target)
        record[name] = {"probabilities": dict(zip(OUTCOMES, outcome_probs(grid).tolist())),
                        "top_three": top_scores(grid)}
    if market is not None:
        record["market"]["observed_at"] = row["odds_observed_at"]
        record["market"]["odds"] = [row[k] for k in ("B365A", "B365D", "B365H")]
    return record


def metrics(grid, home, away, *, outcome=None):
    if not (0 <= home <= MAX_GOALS and 0 <= away <= MAX_GOALS):
        raise ValueError("Observed score outside forecast grid")
    p = outcome_probs(grid) if outcome is None else outcome
    actual = RESULT[home, away]
    order = np.argsort(-grid.ravel(), kind="stable")
    index = np.ravel_multi_index((home, away), grid.shape)
    outcome_loss = -np.log(p[actual])
    score_loss = -np.log(grid[home, away])
    return dict(accuracy=float(p.argmax() == actual), outcome_loss=outcome_loss,
                brier=np.sum((p - np.eye(3)[actual]) ** 2), score_loss=score_loss,
                joint_objective=(outcome_loss + score_loss) / 2,
                exact=float(index == order[0]), top3=float(index in order[:3]),
                top5=float(index in order[:5]), home_mae=abs((grid * HOME).sum() - home),
                away_mae=abs((grid * AWAY).sum() - away),
                total_mae=abs((grid * (HOME + AWAY)).sum() - home - away))


def summarize(records):
    frame = pd.DataFrame(records)
    return {"n": len(frame), **frame.mean().to_dict()}


def replay_snapshot(record, cutoff):
    """Reconstruct both grids and verify the stored issue-time summaries."""
    if record["version"] != VERSION or len(record["rates"]) != 2:
        raise ValueError("Unknown goal model or invalid rates")
    grids = {"independent": grid_for(record["rates"])}
    if "market" in record:
        quote = record["market"]
        if len(quote["odds"]) != 3:
            raise ValueError("Incomplete quote")
        row = dict(zip(("B365A", "B365D", "B365H"), quote["odds"]))
        target = live_market(dict(row, odds_observed_at=quote["observed_at"]), cutoff)
        if target is None:
            raise ValueError("Invalid or unavailable issue-time quote")
        grids["market"] = grid_for(record["rates"], target)
    for name, grid in grids.items():
        p = [record[name]["probabilities"][side] for side in OUTCOMES]
        expected = top_scores(grid)
        saved = record[name]["top_three"]
        if (not np.allclose(p, outcome_probs(grid), atol=1e-10, rtol=0)
                or [r["score"] for r in saved] != [r["score"] for r in expected]
                or not np.allclose([r["probability"] for r in saved],
                                   [r["probability"] for r in expected], atol=1e-10, rtol=0)):
            raise ValueError("Stored forecast differs from goal distribution")
    return grids
