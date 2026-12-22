"""Market-free ensembles and calibration. All transforms are fitted on earlier predictions."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, expit, logit
from sklearn.linear_model import LogisticRegression

from scripts import goal_models as goals
from scripts.boost_search import FAMILIES, normalize
from scripts.train_models import labels

BASE = ("form", *FAMILIES)
METHODS = ("raw", "temperature", "sigmoid")


def reconcile(grid, p):
    """Keep conditional score probabilities given the result from the form model."""
    original = np.array([goals.outcome_probs(g) for g in grid])
    target = normalize(p)
    if original.shape != target.shape:
        raise ValueError("Mismatched score grids and outcomes")
    return grid * (target / original)[:, goals.RESULT]


def context(frame):
    gap = frame.Elo_Diff.to_numpy()
    return np.column_stack([np.ones(len(frame)), np.abs(gap) / 100, gap / 100,
                            frame.Expected_Match_xG.to_numpy() - 2.7,
                            frame.Home_Congestion_Flag, frame.Away_Congestion_Flag])


def stack_features(p):
    return np.log(p[:, :, 1:] / p[:, :, :1]).reshape(len(p), -1)


def fit_ensemble(frame, p):
    y = labels(frame)
    i = np.arange(len(y))
    actual = p[i, :, y]
    size = len(BASE)

    def fixed(w):
        target = actual @ w
        return -np.log(target).mean(), -(actual / target[:, None]).mean(axis=0)

    weights = minimize(fixed, np.full(size, 1/size), jac=True, method="SLSQP", bounds=[(0., 1.)] * size,
                       constraints={"type": "eq", "fun": lambda w: w.sum()-1}, options={"ftol": 1e-11})
    x = context(frame)

    def dynamic(beta):
        w = softmax(x @ beta.reshape(x.shape[1], size), axis=1)
        target = (w * actual).sum(axis=1)
        gradient = x.T @ (w * (1 - actual / target[:, None])) / len(y)
        return -np.log(target).mean() + .005 * beta @ beta, gradient.ravel() + .01 * beta

    adaptive = minimize(dynamic, np.zeros(size * x.shape[1]), jac=True, method="L-BFGS-B")
    if not weights.success or not adaptive.success:
        raise ValueError("Could not fit ensemble weights")
    stack = LogisticRegression(C=.1, max_iter=500).fit(stack_features(p), y)
    return dict(fixed=weights.x.tolist(), dynamic=adaptive.x.reshape(x.shape[1], size).tolist(),
                stack=dict(coef=stack.coef_.tolist(), intercept=stack.intercept_.tolist()))


def predict(frame, p, params):
    outputs = {name: p[:, i] for i, name in enumerate(BASE)}
    outputs["fixed"] = normalize(np.einsum("ijk,j->ik", p, params["fixed"]))
    weights = softmax(context(frame) @ params["dynamic"], axis=1)
    outputs["dynamic"] = normalize((weights[..., None] * p).sum(axis=1))
    stack = params["stack"]
    outputs["stack"] = softmax(stack_features(p) @ np.array(stack["coef"]).T + stack["intercept"], axis=1)
    return outputs


def fit_calibration(p, y):
    def loss(t):
        return -np.log(softmax(np.log(p) / t, axis=1)[np.arange(len(y)), y]).mean()

    temp = minimize_scalar(loss, method="bounded", bounds=(.5, 3))
    if not temp.success:
        raise ValueError(temp.message)
    logits = logit(p)
    curves = [LogisticRegression().fit(logits[:, k:k+1], (y == k).astype(int)) for k in range(3)]
    return dict(temperature=float(temp.x), slopes=[float(c.coef_[0, 0]) for c in curves],
                offsets=[float(c.intercept_[0]) for c in curves])


def calibrate(p, params, method):
    if method == "raw":
        return p
    if method == "temperature":
        return softmax(np.log(p) / params["temperature"], axis=1)
    if method == "sigmoid":
        return normalize(expit(logit(p) * params["slopes"] + params["offsets"]))
    raise ValueError("Unknown calibration method")


def variants(frame, p, ensemble, calibrators):
    return {f"{name}_{method}": calibrate(raw, calibrators[name], method)
            for name, raw in predict(frame, p, ensemble).items() for method in METHODS}
