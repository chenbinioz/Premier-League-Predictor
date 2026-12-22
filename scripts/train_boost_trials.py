"""Local-only fitting, seasonal validation and export of native trial models."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import numpy as np
import pandas as pd

from scripts import boost_ensemble as ensemble, boost_search as search, boost_trials as trials
from scripts import goal_models as goals
from scripts.backtest_goals import deployed_predictions
from scripts.check_production import check
from scripts.train_models import labels
from src.diagnostics import summarize, score_rows, market_benchmark, compare
from src.features.prematch import normalized_market

META = ("2021/22", "2022/23")
CALIBRATE = "2023/24"
SELECT = "2024/25"
EVALUATE = "2025/26"


def fit_base(train, test, params):
    grids = search.form_grids(train, test)
    models = {k: search.fit(k, params[k]["params"], train) for k in search.FAMILIES}
    p = np.stack([np.array([goals.outcome_probs(g) for g in grids]),
                  *[search.normalize(m.predict_proba(test[search.FEATURES])) for m in models.values()]], axis=1)
    return models, grids, p


def seasonal(frame, season, params):
    train, test = search.split(frame, season)
    _, grids, p = fit_base(train, test, params)
    return test, grids, p


def select(frame, params):
    # Each layer sees out-of-season predictions from the previous layer.
    folds = [seasonal(frame, s, params) for s in META]
    meta = ensemble.fit_ensemble(pd.concat([f[0] for f in folds]), np.concatenate([f[2] for f in folds]))
    test, _, p = seasonal(frame, CALIBRATE, params)
    calibrators = {k: ensemble.fit_calibration(v, labels(test)) for k, v in ensemble.predict(test, p, meta).items()}
    test, grids, p = seasonal(frame, SELECT, params)
    choices = ensemble.variants(test, p, meta, calibrators)
    scores = {k: summarize(score_rows(test, ensemble.reconcile(grids, v))) for k, v in choices.items()}
    best = {name: min((f"{name}_{method}" for method in ensemble.METHODS),
                      key=lambda k: scores[k]["joint_objective"]) for name in ensemble.predict(test, p, meta)}
    winner = min(best.values(), key=lambda k: scores[k]["joint_objective"])
    return dict(ensemble=meta, calibrators=calibrators, selected=winner, candidates=list(best.values())), scores


def evaluate(frame, params, meta):
    test, grids, p = seasonal(frame, EVALUATE, params)
    candidates = ensemble.variants(test, p, meta["ensemble"], meta["calibrators"])
    models = {k: score_rows(test, ensemble.reconcile(grids, candidates[k])) for k in meta["candidates"]}
    models["form_raw"] = score_rows(test, grids)
    manifest, holdout, neural, blend, _ = deployed_predictions(frame)
    if not holdout.index.equals(test.index):
        raise ValueError("Production evaluation season changed")
    models["production"] = score_rows(test, neural, blend)
    quotes = [normalized_market((r.B365A, r.B365D, r.B365H)) for r in test.itertuples()]
    return dict(version=manifest["model_version"], scores={k: summarize(v) for k, v in models.items()},
                paired_vs_form=compare(models, "form_raw"), paired_vs_production=compare(models, "production"),
                market_untimed=market_benchmark(test, models, quotes))


def render(report):
    from src.diagnostic_report import interval, table

    evaluation = report["evaluation"]
    scores = evaluation["scores"]
    selected = report["selected"]
    winner = max(scores, key=lambda k: scores[k]["accuracy"])
    sections = [
        "# Boosted model and ensemble trials",
        f"Selection on {report['selection_season']} favoured **{selected}**. The highest outcome accuracy "
        f"on {report['evaluation_season']} came from **{winner}**. Production remains under manual approval.",
        f"## Evaluation on {report['evaluation_season']}",
        table(scores),
        "Outcome and exact-score log losses receive equal weight. Lower values are better. "
        "For each outcome, the form model supplies the relative probabilities of possible scorelines. "
        "Reweighting those three groups makes the grid agree with the outcome forecast. Consequently, "
        "these challengers change how much mass goes to wins and draws, while the score mix within each group stays fixed.",
        "### Paired joint loss differences from uncalibrated form",
        "\n".join(f"- {k} {interval(v)}" for k, v in evaluation["paired_vs_form"]["joint_objective"].items()),
        "Negative values favour the listed model. Intervals resample calendar weeks 2,000 times. "
        "These comparisons are exploratory and the evaluation season has been inspected in earlier phases.",
        "## Local search",
        "| Model | Attempts | Completed | Pruned | Best tuning joint loss |\n|---|---:|---:|---:|---:|",
    ]
    for name, study in report["search"].items():
        sections[-1] += (f"\n| {name} | {study['trials']} | {study['complete']} | "
                         f"{study['trials'] - study['complete']} | {study['joint_loss']:.5f} |")
    sections += [
        f"The tuning seasons were {', '.join(report['tuning'])}. Each base model was refitted on all earlier "
        f"seasons. Ensemble training used {', '.join(report['meta_training'])}. "
        f"Calibration used {report['calibration']}. All {len(report['selection_scores'])} combinations were ranked "
        f"on {report['selection_season']} before the evaluation season was scored.",
        "Fixed weights were " + ", ".join(f"{k} {v:.1%}" for k, v in report["fixed_weights"].items()) + ".",
        "Dynamic weights use the signed and absolute Elo gap, expected total from the shot proxy and each club’s "
        "congestion flag. Stacking uses regularised multinomial regression on log odds.",
        "### Calibration selection by joint loss",
        "| Forecast | Raw | Temperature | Sigmoid | Selected |\n|---|---:|---:|---:|---|",
    ]
    for key in report["candidates"]:
        name, method = key.split("_")
        values = [report["selection_scores"][name + "_" + m]["joint_objective"] for m in ensemble.METHODS]
        sections[-1] += f"\n| {name} | " + " | ".join(f"{x:.5f}" for x in values) + f" | {method} |"
    market = evaluation["market_untimed"]
    if market["n"]:
        sections.append(f"On {market['n']} matches, the separate bookmaker outcome loss was "
                        f"{market['scores']['market']['outcome_loss']:.4f}. Historical quote times are unknown. "
                        "Odds were excluded from training and model selection.")
    sections += ["## Prospective evaluation",
                 f"Trial version `{report['trial_version']}` uses base learners refitted through the end of "
                 f"{report['evaluation_season']}. The daily job will record forecasts for new early-stage fixtures. "
                 "Use paired results against early form and production to assess readiness for promotion."]
    return "\n\n".join(sections) + "\n"


def run():
    check()
    frame = search.history()
    params = search.run(frame)
    # Keep holdout rows inaccessible to calibration and selection.
    meta, validation = select(frame[frame.Season < EVALUATE], params)
    evaluation = evaluate(frame, params, meta)
    # Refresh base learners on all completed seasons only after scoring.
    sample = frame.tail(20)
    models, grids, p = fit_base(frame, sample, params)
    meta.update(training_end=frame.Date.max(), training_matches=len(frame), search_id=search.fingerprint(frame))
    version = trials.publish(models, meta, sample, grids, p)
    report = dict(trial_version=version, search=params, tuning=search.TUNING, meta_training=META,
                  calibration=CALIBRATE, selection_season=SELECT, selection_scores=validation,
                  selected=meta["selected"], candidates=meta["candidates"], fixed_weights=dict(
                      zip(ensemble.BASE, meta["ensemble"]["fixed"])), evaluation_season=EVALUATE,
                  evaluation=evaluation)
    (ROOT / "reports/boost_trials.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (ROOT / "reports/boost_trials.md").write_text(render(report))
    print(version, report["selected"])


if __name__ == "__main__":
    run()
