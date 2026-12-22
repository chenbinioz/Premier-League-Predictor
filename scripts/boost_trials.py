"""Portable, independently versioned trial models. Never load the production artifacts here."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts import boost_ensemble as ensemble, goal_models as goals
from scripts.boost_search import ROOT, FEATURES, normalize
from src.data.state_manager import digest

BUNDLES = ROOT / "models/forecast_trials"
TRIAL_INPUTS = [*FEATURES, "Home_Congestion_Flag", "Away_Congestion_Flag"]
FILES = {"catboost": "catboost.cbm", "lightgbm": "lightgbm.txt", "xgboost": "xgboost.json"}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder):
    from catboost import CatBoostClassifier
    from lightgbm import Booster
    from xgboost import XGBClassifier

    manifest = json.loads((folder / "manifest.json").read_text())
    identity = manifest.pop("id")
    if digest(manifest) != identity or manifest["features"] != FEATURES:
        raise ValueError("Invalid trial manifest or feature order")
    for model, name in FILES.items():
        if checksum(folder / name) != manifest["files"][model]:
            raise ValueError(f"Trial model changed: {model}")
    cat = CatBoostClassifier()
    cat.load_model(str(folder / FILES["catboost"]))
    light = Booster(model_file=str(folder / FILES["lightgbm"]))
    xgb = XGBClassifier(n_jobs=1)
    xgb.load_model(folder / FILES["xgboost"])
    return dict(manifest, id=identity), (cat, light, xgb)


def base_probs(models, frame, grids):
    cat, light, xgb = models
    features = frame[FEATURES]
    return np.stack([np.array([goals.outcome_probs(g) for g in grids]),
                     normalize(cat.predict_proba(features, thread_count=1)),
                     normalize(light.predict(features, num_threads=1)),
                     normalize(xgb.predict_proba(features))], axis=1)


def publish(models, meta, check_frame, check_grids, expected, root=BUNDLES):
    """Check native model round trips before switching the experimental pointer."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "bundle"
        folder.mkdir()
        for family, model in models.items():
            native = model.booster_ if family == "lightgbm" else model
            native.save_model(str(folder / FILES[family]))
        manifest = dict(meta, features=FEATURES, fitted_at=datetime.now(timezone.utc).isoformat(),
                        files={k: checksum(folder / name) for k, name in FILES.items()})
        manifest["id"] = digest(manifest)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        _, loaded = load(folder)
        np.testing.assert_allclose(base_probs(loaded, check_frame, check_grids), expected, atol=1e-7)
        folder.rename(root / manifest["id"])
        pointer = Path(temp) / "active.txt"
        pointer.write_text(manifest["id"] + "\n")
        pointer.replace(root / "active.txt")
    return manifest["id"]


def active(root=BUNDLES):
    pointer = root / "active.txt"
    if not pointer.exists():
        return None
    key = pointer.read_text().strip()
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid trial version")
    meta, models = load(root / key)
    if meta["id"] != key:
        raise ValueError("Trial version mismatch")
    return meta, models


def forecast(bundle, inputs, form):
    meta, models = bundle
    frame = pd.DataFrame([inputs])[TRIAL_INPUTS]
    p = base_probs(models, frame, [form])
    choices = ensemble.variants(frame, p, meta["ensemble"], meta["calibrators"])
    return dict(version=meta["id"], fitted_at=meta["fitted_at"], selected=meta["selected"],
                features={k: inputs[k] for k in TRIAL_INPUTS},
                outcomes={k: choices[k][0].tolist() for k in meta["candidates"] if k != "form_raw"})


def replay(record, form):
    """Use original locked triplets even after the active model has changed."""
    key = record["version"][:12]
    return {f"ml_{name}_{key}": ensemble.reconcile(form[None], [p])[0]
            for name, p in record["outcomes"].items()}
