"""Versioned outcome and exact-score specialists for pre-match trial forecasts."""
from datetime import datetime, timezone
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from scripts import goal_models as goals
from scripts.advanced_goals import negative_binomial
from scripts.boost_ensemble import reconcile
from scripts.boost_search import ROOT, FEATURES, normalize
from scripts.boost_trials import checksum
from scripts.direct_goals import COLUMNS
from scripts.form_specialists import rates
from scripts.target_search import goal_rates
from src.data.state_manager import digest

BUNDLES = ROOT / "models/target_trials"
INPUTS = list(dict.fromkeys(FEATURES + COLUMNS))
FILES = ("home.txt", "away.txt", "default_home.txt", "default_away.txt", "outcomes.cbm")


def probabilities(grids):
    return np.array([goals.outcome_probs(g) for g in grids])


def weight(base, candidate):
    """Minimise held-out negative log likelihood, allowing either endpoint."""
    def loss(w):
        return -np.log((1-w)*base + w*candidate).mean()
    result = minimize_scalar(loss, bounds=(0, 1), method="bounded")
    if not result.success:
        raise ValueError(result.message)
    return float(min((0., result.x, 1.), key=loss))


def learn(form, light, cat, actual):
    home, away = actual.T
    ix = np.arange(len(actual))
    result = goals.RESULT[home, away]
    pf = probabilities(form)[ix, result]
    pl = probabilities(light)[ix, result]
    return dict(catboost=weight(pf, cat[ix, result]),
                lightgbm=weight(form[ix, home, away] / pf, light[ix, home, away] / pl))


def combine(form, light, cat, weights):
    """Separate mixtures for result probabilities and scores conditional on that result."""
    c, l = weights["catboost"], weights["lightgbm"]
    if not (0 <= c <= 1 and 0 <= l <= 1):
        raise ValueError("Invalid specialist weights")
    pf = probabilities(form)
    target = (1-c)*pf + c*normalize(cat)
    return (1-l)*reconcile(form, target) + l*reconcile(light, target)


def grids(form_rates, light_rates, default_rates, cat, weights):
    form, light = (negative_binomial(np.asarray(pair), 0) for pair in (form_rates, light_rates))
    return dict(form=form, lightgbm=light, default_lightgbm=negative_binomial(np.asarray(default_rates),0),
                catboost=reconcile(form, cat),
                combined=combine(form, light, cat, weights))


def predict(models, frame):
    meta, regressors, classifier = models
    return (rates(frame, meta["form"]), goal_rates(regressors[:2], frame), goal_rates(regressors[2:], frame),
            normalize(classifier.predict_proba(frame[FEATURES], thread_count=1)))


def load(folder, expected):
    from lightgbm import Booster
    from catboost import CatBoostClassifier

    meta = json.loads((folder / "manifest.json").read_text())
    if digest(meta) != expected or meta["inputs"] != INPUTS:
        raise ValueError("Target model manifest mismatch")
    for f in FILES:
        if checksum(folder / f) != meta["files"][f]:
            raise ValueError(f"Target model checksum mismatch for {f}")
    regressors = [Booster(model_file=str(folder / f)) for f in FILES[:-1]]
    classifier = CatBoostClassifier()
    classifier.load_model(str(folder / FILES[-1]))
    return dict(meta, version=expected), regressors, classifier


def active(root=BUNDLES):
    pointer = root / "active.txt"
    if not pointer.exists():
        return None
    key = pointer.read_text().strip()
    if len(key) != 64 or set(key) - set("0123456789abcdef"):
        raise ValueError("Invalid target model id")
    return load(root / key, key)


def export(models, sample, root=BUNDLES):
    meta, regressors, classifier = models
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        for model, name in zip([*regressors, classifier], FILES, strict=True):
            model.save_model(str(folder / name))
        data = dict(meta, inputs=INPUTS, files={f: checksum(folder / f) for f in FILES},
                    fitted_at=datetime.now(timezone.utc).isoformat())
        key = digest(data)
        (folder / "manifest.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        restored = load(folder, key)
        for a,b in zip(predict(restored, sample), predict(models, sample), strict=True):
            np.testing.assert_allclose(a,b,atol=1e-8)
        folder.rename(root / key)
        pointer = Path(tmp) / "active.txt"
        pointer.write_text(key+"\n")
        pointer.replace(root / "active.txt")
    return key


def snapshot(bundle, inputs):
    meta = bundle[0]
    form, light, default, cat = predict(bundle, pd.DataFrame([inputs]))
    return dict(version=meta["version"], fitted_at=meta["fitted_at"], weights=meta["weights"],
                form=form[0].tolist(), light=light[0].tolist(), default=default[0].tolist(), cat=cat[0].tolist())


def replay(record):
    version = record["version"][:12]
    outputs = grids([record["form"]], [record["light"]], [record["default"]], [record["cat"]], record["weights"])
    return {f"target_{k}_{version}": v[0] for k,v in outputs.items()}
