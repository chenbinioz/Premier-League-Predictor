"""Compare conditional scoring models on identical chronological forecasts."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts import boost_search as search, joint_scores as joint, score_calibration as cal
from scripts.backtest_calibration import TEST
from scripts.backtest_goals import deployed_predictions
from scripts.boost_ensemble import reconcile
from scripts.check_production import check
from src.diagnostics import compare, score_rows, summarize
from src.joint_score_report import render

DEVELOPMENT = ("2020/21", "2021/22", "2022/23")


def historical_counts(train, test):
    order, n = cal.available_results(train, test)
    observed = joint.counts(test.FTHG.to_numpy(), test.FTAG.to_numpy())[order]
    cumulative = np.concatenate([np.zeros((1, 3, 3), dtype=int), observed.cumsum(axis=0)])
    return cumulative[n]


def folds(frame):
    past, labels = [], []
    for season in sorted(frame.Season.unique())[1:]:
        train, test = search.split(frame, season)
        form = search.form_grids(train, test)
        scale, _ = cal.historical_factors(train, test)
        base = cal.adjust(form, scale)
        if season in DEVELOPMENT + TEST:
            earlier, actual = np.concatenate(past), np.concatenate(labels)
            params = {name: joint.fit(earlier, actual, context=(name == "context"))
                      for name in ("groups", "context")}
            candidates = {name: joint.apply(base, model) for name, model in params.items()}
            current = historical_counts(train, test)
            history = joint.history(train, current)
            candidates["shared"] = joint.adapt(form, history["historical"], current)
            candidates.update(joint.candidates(form, base, history))
            yield season, test, dict(form=form, season=base, **candidates), params
        past.append(base)
        labels.append(test[["FTHG", "FTAG"]].to_numpy(int))


def assess(frame, models, probabilities=None):
    rows, metrics = {}, {}
    h, a = frame.FTHG.to_numpy(int), frame.FTAG.to_numpy(int)
    for name, grids in models.items():
        data = score_rows(frame, grids, probabilities)
        data["score_brier"] = 1 + (grids ** 2).sum(axis=(1, 2)) - 2 * grids[np.arange(len(frame)), h, a]
        for event, mask in joint.EVENTS.items():
            data[event] = (grids[:, mask].sum(axis=1) - mask[h, a]) ** 2
        rows[name] = data
        metrics[name] = dict(**summarize(data), score_brier=float(data.score_brier.mean()),
                             events=cal.diagnostics(grids, h, a))
    return dict(scores=metrics, paired_vs_season=compare(rows, "season",
                ["score_loss", "score_brier", "exact", "top3", *joint.EVENTS]))


def pooled(runs, seasons):
    frame = pd.concat([runs[s][0] for s in seasons], ignore_index=True)
    models = {k: np.concatenate([runs[s][1][k] for s in seasons]) for k in runs[seasons[0]][1]}
    return assess(frame, models)


def run(frame):
    version = check()
    runs = {s: (test, grids, params) for s, test, grids, params in folds(frame)}
    dev = pooled(runs, DEVELOPMENT)
    choice = min(("groups", "context"), key=lambda name: dev["scores"][name]["score_loss"])
    manifest, test, raw, blend, _ = deployed_predictions(frame)
    season = manifest["training"]["test_season"]
    if manifest["model_version"] != version or not test.equals(runs[season][0]):
        raise ValueError("Mismatched approved model or fixtures")
    models = {k: reconcile(g, blend) for k, g in runs[season][1].items()}
    return dict(version=joint.VERSION, penalty=joint.PENALTY, prior=joint.PRIOR, approved=version, selected=choice,
                development=dev, evaluation=pooled(runs, TEST),
                seasons={s: assess(runs[s][0], runs[s][1]) for s in TEST},
                fits={s: run[2] for s, run in runs.items()},
                production=dict(season=season, **assess(test, dict(production=np.asarray(raw), **models), blend)))


if __name__ == "__main__":
    report = run(search.history())
    path = ROOT / "reports/joint_scores.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".md").write_text(render(report))
    print(path)
