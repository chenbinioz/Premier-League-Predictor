"""Local resumable searches for exact score hits and 1X2 hits on earlier seasons."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from filelock import FileLock

from scripts import boost_search as search
from scripts.advanced_goals import negative_binomial
from scripts.direct_goals import COLUMNS
from scripts.train_models import labels

NAMES = ("lightgbm", "catboost")


def fit_goals(train, params):
    from lightgbm import LGBMRegressor
    def fit(target):
        model = LGBMRegressor(objective="poisson", n_estimators=params["trees"],
                              max_depth=params["depth"], num_leaves=2**params["depth"],
                              learning_rate=params["rate"], reg_lambda=params["l2"],
                              colsample_bytree=params["columns"], subsample=params["rows"],
                              subsample_freq=1, min_child_samples=params["minimum"],
                              random_state=42, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
        return model.fit(train[COLUMNS], train[target]).booster_
    return [fit("FTHG"), fit("FTAG")]


def goal_rates(models, test):
    return np.column_stack([m.predict(test[COLUMNS], num_threads=1) for m in models])


def hit_objective(p, y):
    """Prioritise correct first picks. A bounded log-loss tiebreak cannot overturn a hit."""
    prob = p[np.arange(len(y)), y]
    hits = int((p.argmax(axis=1) == y).sum())
    loss = -np.log(prob.clip(1e-15)).mean()
    return (len(y) - hits + .5 * loss / (1 + loss)) / len(y), hits, float(loss)


def score(family, params, train, test):
    if family == "catboost":
        model = search.fit(family, params, train)
        return search.normalize(model.predict_proba(test[search.FEATURES], thread_count=1)), labels(test)
    grid = negative_binomial(goal_rates(fit_goals(train, params), test), 0)
    target = np.ravel_multi_index((test.FTHG.to_numpy(int), test.FTAG.to_numpy(int)), grid.shape[1:])
    return grid.reshape(len(test), -1), target


def tune(name, folds, folder, limit):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(folder/f"{name}.log")))
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                direction="minimize", pruner=optuna.pruners.MedianPruner(n_startup_trials=12))
    for t in study.trials:
        if t.state.name == "RUNNING":
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    done = [t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")]
    study.sampler = optuna.samplers.TPESampler(seed=131 + len(study.trials))

    def objective(trial):
        params = search.parameters(trial, name)
        predictions, actual = [], []
        for i, (train, test) in enumerate(folds):
            p, y = score(name, params, train, test)
            predictions.append(p)
            actual.append(y)
            value, hits, loss = hit_objective(np.vstack(predictions), np.concatenate(actual))
            if i < len(folds)-1:
                trial.report(value, i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        trial.set_user_attr("hits", hits)
        trial.set_user_attr("log_loss", loss)
        return value

    def progress(study, trial):
        done.append(trial)
        if len(done) % 10 == 0:
            print(name, len(done), study.best_trial.user_attrs, flush=True)
        if search.plateau(done):
            study.stop()

    if len(done) < limit and not search.plateau(done):
        study.optimize(objective, n_trials=limit-len(done), callbacks=[progress])
    return dict(trials=len(done), completed=sum(t.state.name == "COMPLETE" for t in done),
                plateau=search.plateau(done), params=study.best_params, **study.best_trial.user_attrs)


def run(frame, limit=500):
    if not 1 <= limit <= 500:
        raise ValueError("Trial limit outside 1-500")
    folds = [search.split(frame, s) for s in search.TUNING]
    key = hashlib.sha256(Path(__file__).read_bytes() + search.fingerprint(frame).encode()
                         + frame.loc[frame.Season <= search.TUNING[-1], COLUMNS].to_csv(index=False).encode()).hexdigest()
    folder = search.DIRECTORY / ("targets-" + key)
    folder.mkdir(exist_ok=True, parents=True)
    with FileLock(str(folder / "search.lock"), timeout=0):
        results = {k: tune(k, folds, folder, limit) for k in NAMES}
        (folder / "results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(run(search.history()))
