"""Compare direct score models and prior-event features using paired seasonal replays."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from scripts import advanced_goals, direct_goals, event_archive, goal_models as goals
from scripts.backtest_models import replay
from scripts.boost_search import split, form_grids
from src.diagnostics import compare, score_rows, summarize
from src.features.events import GROUPS, enrich
from src.diagnostic_report import table

HOLDOUT = "2023/24"


def predict_features(train, test, names):
    columns = goals.COLUMNS + [c for k in names for c in GROUPS[k]]
    if not np.isfinite(train[columns]).all().all() or not np.isfinite(test[columns]).all().all():
        raise ValueError(f"Incomplete coverage for {names}")
    rates = goals.predict_rates(goals.fit_rates(train, columns), test)
    return advanced_goals.negative_binomial(rates, 0)


def fit_mixture(development):
    """Learn one simplex of grid weights from earlier out-of-season predictions."""
    reference = development["form"]
    keys = ["Season","Date","HomeTeam","AwayTeam"]
    if any(not rows[keys].equals(reference[keys]) for rows in development.values()):
        raise ValueError("Misaligned predictions for grid mixture")
    evidence = np.column_stack([np.exp(-np.r_[r.score_loss, r.outcome_loss]) for r in development.values()])

    def objective(weights):
        probability = evidence @ weights
        return -np.log(probability).mean(), -(evidence / probability[:, None]).mean(axis=0)

    n = len(development)
    fit = minimize(objective, np.full(n, 1/n), jac=True, method="SLSQP", bounds=[(0,1)]*n,
                   constraints={"type":"eq", "fun":lambda w: w.sum()-1}, options={"ftol":1e-12})
    if not fit.success:
        raise ValueError(fit.message)
    return dict(zip(development, (fit.x / fit.x.sum()).tolist()))


def season_rows(frame, seasons, specs=None, weights=None):
    batches = []
    for season in seasons:
        train, test = split(frame, season)
        if len(test) != 380:
            raise ValueError(f"Incomplete fold {season}")
        if specs is None:
            grids = direct_goals.predict(train, test)
        else:
            grids = {name: predict_features(train, test, groups) for name, groups in specs.items()}
        grids["form"] = form_grids(train, test)
        if weights is not None:
            grids["grid_blend"] = sum(weight * grids[k] for k, weight in weights.items())
        batches.append({name: score_rows(test, grid) for name, grid in grids.items()})
    return {k: pd.concat([b[k] for b in batches], ignore_index=True) for k in batches[0]}


def assess(rows):
    return dict(scores={k: summarize(v) for k, v in rows.items()},
                seasons={s: {k: summarize(v[v.Season == s]) for k, v in rows.items()}
                         for s in rows["form"].Season.unique()},
                paired=compare(rows, "form", ["joint_objective","outcome_loss","score_loss","accuracy","exact","top3"]))


def experiment(frame, first, groups=None):
    seasons = sorted(s for s in frame.Season.unique() if s >= first)
    development = [s for s in seasons if s < HOLDOUT]
    final = [s for s in seasons if s >= HOLDOUT]
    specs = None if groups is None else {g:[g] for g in groups}
    prior = frame[frame.Season < HOLDOUT]
    dev = season_rows(prior, development, specs)
    if groups is not None:
        # Pick combinations using development fixtures only.
        ranking = sorted(groups, key=lambda k: dev[k].joint_objective.mean())
        combinations = {"best_pair": ranking[:2], "all_features": list(groups)}
        combined = season_rows(prior, development, combinations)
        specs.update(combinations)
        dev.update(combined)
    chosen = min(dev, key=lambda k: dev[k].joint_objective.mean())
    weights = fit_mixture(dev)
    later = season_rows(frame, final, specs, weights)
    evaluation = assess(later)
    keep = []
    for k, loss in evaluation["paired"]["joint_objective"].items():
        if (k == chosen and loss["interval_95"][1] < 0
                and all(evaluation["paired"][m][k]["delta"] < 0 for m in ("outcome_loss","score_loss"))):
            keep.append(k)
    return dict(specifications=specs, selected=chosen, mixture=weights, development=assess(dev), evaluation=evaluation,
                qualified_for_further_trial=keep)


def run():
    torch.set_num_threads(1)
    event_archive.sync()
    raw = event_archive.history()
    frame = replay(raw, 24, 3)
    observed, coverage = event_archive.observations(frame)
    data = enrich(frame, observed)
    common = data[data.Season.between("2017/18", "2024/25")]
    return dict(coverage=coverage, horizon_hours=24, assumed_event_lag_hours=24,
                direct=experiment(data, "2018/19"),
                common=experiment(common, "2020/21", list(GROUPS)),
                shots=experiment(data, "2018/19", ["shot_quality", "set_pieces", "style"]),
                personnel=experiment(data[data.Season >= "2017/18"], "2020/21",
                                     ["keeper","players","shot_quality","set_pieces","style"]))


def interval(entry):
    low, high = entry["interval_95"]
    return f"{entry['delta']:+.6f} (95% interval {low:+.6f} to {high:+.6f})"


def render(result):
    counts = result["coverage"].values()
    parts = ["# Independent scoreline and event trials",
             f"{380*len(counts):,} fixtures, {sum(x['shots'] for x in counts):,} shot records and "
             f"{sum(x['appearances'] for x in counts):,} player appearances. The forecast horizon and assumed "
             "event publication delay are each 24 hours. Each season uses only earlier seasons for training.",
             "Outcome and exact-score log losses carry equal weight. Lower is better. Each comparison uses "
             "the same matches and training seasons as its form baseline. Development ends in 2022/23. "
             "The best pair uses the two groups with lowest development loss. Later results are exploratory "
             "because prior phases have examined these seasons."]
    direct = result["direct"]["evaluation"]["scores"]
    best = max(direct, key=lambda k: direct[k]["exact"])
    hits = {k: round(m["n"] * m["exact"]) for k, m in direct.items()}
    qualified = [f"{k} / {model}" for k in ("direct", "common", "shots", "personnel")
                 for model in result[k]["qualified_for_further_trial"]]
    parts += ["## Decision",
              "Candidates meeting the joint review rule include " + ", ".join(qualified) + "." if qualified
              else "No development selection met the joint review rule. Keep the approved production model unchanged.",
              f"Among independent models, {best} hit {hits[best]} exact scores versus {hits['form']} for form "
              f"on {direct['form']['n']} matches. The full distribution matters too. "
              f"Joint loss was {direct[best]['joint_objective']:.4f} versus {direct['form']['joint_objective']:.4f}. "
              "The additional grid blends were exploratory follow-ups after examining individual results."]
    for key, title in (("direct","Independent score distributions"), ("common","All six feature groups"),
                       ("shots","Full shot history"), ("personnel","Player and shot history")):
        block = result[key]
        later = block["evaluation"]
        years = list(later["seasons"])
        parts += [f"## {title}", f"Evaluation covers {years[0]} through {years[-1]}. "
                  f"Development selected **{block['selected']}**.", table(later["scores"])]
        if block["specifications"]:
            parts.append("The selected pair combines " + " and ".join(block["specifications"]["best_pair"]) + ".")
        parts.append("The exploratory grid blend uses development predictions only to fit weights. " +
                     ", ".join(f"{name} {weight:.1%}" for name, weight in block["mixture"].items() if weight > .0005))
        parts.append("Joint loss differences from form with paired 95% intervals\n\n" +
                     "\n".join(f"- {k} {interval(v)}" for k,v in later["paired"]["joint_objective"].items()))
    exact = result["direct"]["evaluation"]["paired"]["exact"]
    details = []
    for name, item in exact.items():
        lo, hi = item["interval_95"]
        details.append(f"- {name} {100*item['delta']:+.2f} points ({lo*100:+.2f} to {hi*100:+.2f})")
    parts += ["## Exact-score hit rates for independent models",
              "Percentage-point differences from form with paired 95% intervals",
              "\n".join(details),
              "## Scope and limitations",
              "The neural network learns all 169 probabilities together. Boosted regressors learn a goal rate for each "
              "side. The statistical models estimate dispersion and shared scoring from training results. "
              "All match outcome probabilities are sums of score probabilities.",
              "The keeper estimate uses past full-match saves and goals conceded. Post-shot xG is unavailable. "
              "Player projections use prior appearances and same-role replacement estimates. The historical "
              "archive lacks timestamped injuries and pre-match lineup announcements. Pressing data ends in 2024/25.",
              "The review rule requires the development choice to beat form on both later losses with the upper "
              "paired joint-loss bound below zero. The 2,000 week-block resamples have no multiple-testing adjustment. "
              "Any production change requires separate manual approval.",
              "Sources include Understat via [xGTables](https://www.xgtables.io/understat-data/), "
              "[Douglas BC](https://github.com/douglasbc/scraping-understat-dataset) and "
              "[the team archive](https://huggingface.co/datasets/ganendraditya/understat-data), "
              "plus [Football-Data](https://www.football-data.co.uk/englandm.php) for results."]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    result = run()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "event_trials.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (args.output_dir / "event_trials.md").write_text(render(result))


if __name__ == "__main__":
    main()
