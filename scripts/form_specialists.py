"""Market-free form challengers. Batch backtests and single-fixture trials share this code."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from scripts import goal_models as goals
from scripts.advanced_goals import negative_binomial, normalize
from scripts.backtest_players import export_rates

VERSION = "form-specialists-v1"
LEVELS = ["Adjusted_Attack_Sum_10", "Adjusted_Defense_Sum_10"]
INPUTS = goals.COLUMNS + LEVELS
TOTAL = ["Expected_Match_xG", *LEVELS, "Close", "Gap"]
DRAW = ["Close", "Expected_Match_xG", "Gap"]
DIAGONAL = goals.HOME == goals.AWAY


def design(frame):
    data = frame[INPUTS].astype(float).copy()
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Missing or invalid specialist inputs")
    data["Gap"] = data.Elo_Diff.abs() / 100
    # Smooth response rather than a jump at the 50-point evaluation boundary.
    data["Close"] = np.exp(-.5 * (data.Gap / .5) ** 2)
    return data


def linear(frame, params):
    weights = params["coefficients"]
    return params["intercept"] + frame[list(weights)].to_numpy() @ np.array(list(weights.values()))


def rates(frame, params):
    return np.exp(np.column_stack([linear(frame, p) for p in params]))


def export(scaler, coef, intercept):
    weights = coef / scaler.scale_
    return dict(intercept=float(intercept - weights @ scaler.mean_),
                coefficients=dict(zip(scaler.feature_names_in_, weights.tolist())))


def fit_draw(data, grid, target):
    """Fit a regularized residual on the form model's draw log odds."""
    scaler = StandardScaler().fit(data[DRAW])
    x = np.column_stack([np.ones(len(data)), scaler.transform(data[DRAW])])
    offset = logit(grid[:, DIAGONAL].sum(axis=1))

    def objective(beta):
        eta = offset + x @ beta
        value = (np.logaddexp(0, eta) - target * eta).mean() + .05 * (beta @ beta)
        return value, x.T @ (expit(eta) - target) / len(target) + .1 * beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return export(scaler, fit.x[1:], fit.x[0])


def fit(train):
    data = design(train)
    base = export_rates(train, goals.COLUMNS)
    form = negative_binomial(rates(data, base), 0)
    scale = StandardScaler().fit(data[TOTAL])
    total = PoissonRegressor(alpha=.1).fit(scale.transform(data[TOTAL]), train.FTHG + train.FTAG)
    return dict(version=VERSION, matches=len(train), form=base, levels=export_rates(train, INPUTS),
                total=export(scale, total.coef_, total.intercept_),
                draw=fit_draw(data, form, (train.FTHG == train.FTAG).to_numpy(float)))


def adjust_draw(grid, delta):
    """Apply the fitted odds multiplier while preserving relative non-draw odds."""
    adjusted = grid.copy()
    adjusted[:, DIAGONAL] *= np.exp(delta[:, None])
    return normalize(adjusted)


def predict(params, frame):
    if params["version"] != VERSION:
        raise ValueError("Unknown form specialist version")
    data = design(frame)
    base_rates = rates(data, params["form"])
    base = negative_binomial(base_rates, 0)
    combined = rates(data, params["levels"])
    total = np.exp(linear(data, params["total"]))[:, None]
    delta = linear(data, params["draw"])
    # Allocate the specialist total in proportion to the existing scoring rates.
    return dict(form=base, levels=negative_binomial(combined, 0),
                totals=negative_binomial(total * base_rates / base_rates.sum(axis=1, keepdims=True), 0),
                draws=adjust_draw(base, delta))


def with_squad(form, squad):
    """Fixed equal mixture of complete grids, retaining a coherent result distribution."""
    return .5 * form + .5 * squad


def live(params, inputs, stage, squad=None):
    grids = predict(params, pd.DataFrame([inputs]))
    if stage == "early":
        return {"early_" + name: grid[0] for name, grid in grids.items()}
    if stage not in ("projected", "reported") or squad is None:
        raise ValueError("Missing player-stage forecast")
    form = grids["form"][0]
    return {stage + "_form": form, stage + "_blend": with_squad(form, squad)}
