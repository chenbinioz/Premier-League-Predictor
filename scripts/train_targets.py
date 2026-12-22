"""Local specialist training with distinct tuning, mixture-fitting and evaluation seasons."""
import os
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS","1")

import numpy as np
import pandas as pd

from scripts import boost_search as search, target_search, target_models as target, direct_goals
from scripts.advanced_goals import negative_binomial
from scripts.backtest_players import export_rates
from scripts.check_production import check
from scripts.goal_models import COLUMNS
from src.diagnostic_report import interval, table
from src.diagnostics import compare, score_rows, summarize

MIX = ("2021/22","2022/23")
TEST = ("2023/24","2024/25","2025/26")


def fit(train, tuning):
    meta = dict(form=export_rates(train, COLUMNS), train_end=train.Date.max(), n=len(train))
    defaults = [direct_goals.regressor("lightgbm").fit(train[direct_goals.COLUMNS],train[y]).booster_
                for y in ("FTHG", "FTAG")]
    return (meta, target_search.fit_goals(train, tuning["lightgbm"]["params"]) + defaults,
            search.fit("catboost", tuning["catboost"]["params"], train))


def fold(frame, season, tuning):
    train, test = search.split(frame, season)
    return test, *target.predict(fit(train, tuning), test)


def learn(frame, tuning):
    folds = [fold(frame, season, tuning) for season in MIX]
    actual = np.vstack([f[0][["FTHG","FTAG"]].to_numpy(int) for f in folds])
    form, light, cat = [np.vstack([f[i] for f in folds]) for i in (1, 2, 4)]
    return target.learn(negative_binomial(form,0),negative_binomial(light,0),cat,actual)


def evaluate(frame, tuning, weights):
    folds = []
    for season in TEST:
        test, form, light, default, cat = fold(frame, season, tuning)
        grids = target.grids(form,light,default,cat,weights)
        folds.append({k:score_rows(test,g) for k,g in grids.items()})
    rows = {k:pd.concat([f[k] for f in folds],ignore_index=True) for k in folds[0]}
    return dict(scores={k:summarize(v) for k,v in rows.items()},
                seasons={s:{k:summarize(v) for k,v in f.items()} for s,f in zip(TEST,folds,strict=True)},
                paired_vs_form=compare(rows,"form",["accuracy","exact","top3","joint_objective","outcome_loss","score_loss"]),
                lightgbm_comparison=compare({k:rows[k] for k in ("lightgbm","default_lightgbm")},
                                             "default_lightgbm",["exact","score_loss"]))


def render(report):
    names = {"form": "Form", "catboost": "CatBoost", "default_lightgbm": "Baseline LightGBM",
             "lightgbm": "Tuned LightGBM", "combined": "Combined"}
    scores = report["scores"]
    weights = report["weights"]

    def results(values):
        return table({name: values[key] for key, name in names.items()})

    def hits(model, metric):
        return round(scores[model]["n"] * scores[model][metric])

    paired = report["paired_vs_form"]
    lines = [
        "# Match outcome and exact score trials",
        "Trial only. The form reference uses the same historical data as the specialist models. "
        "Production is evaluated separately on shared pre-match forecasts.",
        results(scores),
        "Outcome and exact show the fraction of correct first picks. Top 3 counts matches where any "
        "of the three most probable scores was correct. Joint loss averages the two log losses. "
        "Lower losses mean more probability went to the results that occurred.",
        "## What changed",
        f"Compared with form, the combined forecast changed the number of correct outcomes by "
        f"{hits('combined', 'accuracy') - hits('form', 'accuracy'):+d} and correct scores by "
        f"{hits('combined', 'exact') - hits('form', 'exact'):+d}. "
        f"The change in joint loss was {interval(paired['joint_objective']['combined'])}.",
        f"Tuned LightGBM picked {hits('lightgbm', 'exact')} exact scores correctly. "
        f"The existing fixed settings picked {hits('default_lightgbm', 'exact')}. "
        f"The change in hit rate as a proportion was {interval(report['lightgbm_comparison']['exact']['lightgbm'])}. "
        "The fixed settings were added as a comparison after inspecting the tuned results.",
        "Intervals use 2,000 paired resamples of calendar weeks within seasons. Earlier experiments "
        "also examined these seasons. Use new fixtures to check whether any gains persist.",
        "## How the models were tested",
        "Each season uses only earlier seasons for training. The replay uses the standard history from "
        "2015/16, a 24-hour forecasting horizon and a three-hour delay for results. The event study "
        "used supplemental history from 2014/15. Compare models within each study. No odds enter these forecasts.",
        f"During {', '.join(report['tuning_seasons'])}, CatBoost optimised correct outcomes "
        f"over {report['tuning']['catboost']['trials']} attempts. LightGBM optimised exact scores "
        f"over {report['tuning']['lightgbm']['trials']} attempts using separate home and away goal rates. "
        "Log loss breaks ties in the number of correct picks.",
        f"Predictions from {', '.join(report['mixture_seasons'])} determined the mixture by minimising log loss. "
        f"CatBoost supplies {weights['catboost']:.2%} of the combined outcome probabilities. "
        f"Tuned LightGBM supplies {weights['lightgbm']:.2%} of the score probabilities conditional on each outcome. "
        "Form supplies the balance in each case. The standalone CatBoost row uses form for scores within each outcome.",
        "## Season results",
    ]
    for season in report["evaluation_seasons"]:
        lines.extend([f"### {season}", results(report["seasons"][season])])
    lines.append(f"Trial bundle `{report['version']}`. [Parameters and paired comparisons](target_trials.json)")
    return "\n\n".join(lines) + "\n"


def run():
    check()
    frame = search.history()
    tuning = target_search.run(frame[frame.Season <= search.TUNING[-1]])
    weights = learn(frame[frame.Season < TEST[0]],tuning)
    evaluation = evaluate(frame, tuning, weights)
    models = fit(frame, tuning)
    models[0].update(weights=weights,tuning=tuning)
    version = target.export(models,frame.tail(20))
    report = dict(version=version, tuning_seasons=search.TUNING, tuning=tuning,
                  mixture_seasons=MIX, weights=weights, evaluation_seasons=TEST, **evaluation)
    (ROOT / "reports/target_trials.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (ROOT / "reports/target_trials.md").write_text(render(report))
    print(version, weights)


if __name__ == "__main__":
    run()
