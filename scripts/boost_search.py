"""Local Optuna studies. Only the three development folds enter tuning."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from filelock import FileLock

from scripts import goal_models as goals
from scripts.advanced_goals import negative_binomial
from scripts.backtest_models import replay
from scripts.form_specialists import INPUTS
from scripts.shadow_forecasts import HISTORY
from scripts.train_models import labels
from src.data.state_manager import SEASON, digest
from src.features.prematch import XGB_BASE_FEATURES

FAMILIES = ("catboost", "lightgbm", "xgboost")
FEATURES = list(dict.fromkeys([*XGB_BASE_FEATURES, *INPUTS, "Dynamic_Home_Rate", "Dynamic_Away_Rate"]))
TUNING = ("2018/19", "2019/20", "2020/21")
DIRECTORY = ROOT / "data/optimisation"


def history():
    raw = pd.concat([pd.read_csv(p) for p in HISTORY], ignore_index=True)
    frame = replay(raw[raw.Season < SEASON], 24, 3)
    if not frame.groupby("Season").size().eq(380).all():
        raise ValueError("Incomplete season")
    return frame


def split(frame, season):
    train, test = frame[frame.Season < season], frame[frame.Season == season]
    available = pd.to_datetime(train.result_available_utc, utc=True)
    if train.empty or test.empty or not (available < pd.to_datetime(test.cutoff_utc, utc=True).min()).all():
        raise ValueError(f"Missing or overlapping training history for {season}")
    return train, test


def form_grids(train, test):
    rates = goals.predict_rates(goals.fit_rates(train), test)
    return negative_binomial(rates, 0)


def normalize(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Invalid away/draw/home probabilities")
    return p / p.sum(axis=1, keepdims=True)


def conditional_cost(test, grid):
    """Score loss = outcome loss + fixed conditional score loss."""
    i = np.arange(len(test))
    actual = grid[i, test.FTHG.to_numpy(int), test.FTAG.to_numpy(int)]
    result = np.array([goals.outcome_probs(g) for g in grid])[i, labels(test)]
    return -np.log(actual / result)


def parameters(trial, family):
    trial.suggest_int("trees", 40, 240, step=20)
    trial.suggest_int("depth", 2, 5)
    trial.suggest_float("rate", .01, .15, log=True)
    trial.suggest_float("l2", .5, 30, log=True)
    if family == "catboost":
        trial.suggest_float("random_strength", .1, 4, log=True)
    else:
        trial.suggest_float("columns", .5, 1.)
        trial.suggest_float("rows", .6, 1.)
        trial.suggest_int("minimum", 5, 60)
    return trial.params


def fit(family, params, train):
    common = dict(n_estimators=params["trees"], max_depth=params["depth"],
                  learning_rate=params["rate"], reg_lambda=params["l2"], random_state=42)
    if family == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(**common, loss_function="MultiClass", thread_count=1, verbose=False,
                                   allow_writing_files=False, random_strength=params["random_strength"])
    else:
        common.update(n_jobs=1, subsample=params["rows"], colsample_bytree=params["columns"])
        if family == "lightgbm":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(**common, objective="multiclass", verbosity=-1, subsample_freq=1,
                                   num_leaves=2**params["depth"], min_child_samples=params["minimum"],
                                   deterministic=True, force_col_wise=True)
        elif family == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier(**common, objective="multi:softprob", tree_method="hist",
                                  min_child_weight=params["minimum"])
        else:
            raise ValueError(family)
    model.fit(train[FEATURES], labels(train))
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("Unexpected class order")
    return model


def fingerprint(frame):
    keys = ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", *FEATURES]
    return digest(dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       versions={k: importlib.metadata.version(k) for k in (*FAMILIES, "optuna")},
                       training=frame.loc[frame.Season <= TUNING[-1], keys].to_dict("records")))


def plateau(trials):
    best, last = float("inf"), 0
    for i, trial in enumerate(trials, 1):
        if trial.state.name == "COMPLETE" and trial.value < best - .0002:
            best, last = trial.value, i
    return len(trials) >= 50 and len(trials) - last >= 30


def tune(family, folds, folder, limit):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(folder / f"{family}.log")))
    study = optuna.create_study(study_name=family, storage=storage, load_if_exists=True,
                                direction="minimize", pruner=optuna.pruners.MedianPruner(n_startup_trials=12))
    # The outer file lock excludes a second writer. Interrupted trials can be retired safely.
    for t in study.trials:
        if t.state.name == "RUNNING":
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    prior = [t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")]
    study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials))

    def objective(trial):
        params = parameters(trial, family)
        losses = []
        for i, (train, test, cost) in enumerate(folds):
            model = fit(family, params, train)
            p = normalize(model.predict_proba(test[FEATURES]))
            losses.append(-np.log(p[np.arange(len(test)), labels(test)]) + .5 * cost)
            if i < len(folds) - 1:
                trial.report(float(np.mean(losses)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(losses))

    def progress(study, trial):
        prior.append(trial)
        if len(prior) % 10 == 0:
            print(family, len(prior), study.best_value, flush=True)
        if plateau(prior):
            study.stop()

    if len(prior) < limit and not plateau(prior):
        study.optimize(objective, n_trials=limit - len(prior), callbacks=[progress])
    return dict(trials=len(prior), complete=sum(t.state.name == "COMPLETE" for t in prior),
                stopped_for_plateau=plateau(prior), params=study.best_params, joint_loss=study.best_value)


def run(frame, limit=500):
    if not 1 <= limit <= 500:
        raise ValueError("Choose 1 to 500 trials per model")
    key = fingerprint(frame)
    folder = DIRECTORY / key
    folder.mkdir(parents=True, exist_ok=True)
    folds = []
    for season in TUNING:
        train, test = split(frame, season)
        folds.append((train, test, conditional_cost(test, form_grids(train, test))))
    with FileLock(str(folder / "search.lock"), timeout=0):
        result = {name: tune(name, folds, folder, limit) for name in FAMILIES}
        (folder / "best.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=500)
    print(json.dumps(run(history(), parser.parse_args().trials), indent=2))
