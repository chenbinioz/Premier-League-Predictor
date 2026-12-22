"""Evaluate challengers and explain verified forecasts without promoting or writing any models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import xgboost as xgb

from models.neural_dixon_coles import predict_scoreline_grid
from scripts import goal_models as goals
from scripts.backtest_goals import deployed_predictions
from scripts.backtest_models import replay
from scripts.check_production import check
from scripts.audit_project import audit
from scripts.predict_next_gameweek import DEFAULT_DB_PATH, XGB_FEATURE_COLS, _load_xgb
from scripts.shadow_forecasts import HISTORY
from scripts.trial_evaluation import settled
from scripts.trial_models import distributions
from src.dashboard import read_season
from src.diagnostic_report import render
from src.data.state_manager import SEASON
from src.diagnostics import (OUTCOME, compare, diagnostics, market_benchmark, outcome_rows,
                             previous_clubs, score_rows, summarize)
from src.evaluation import market_triplet
from src.features.prematch import normalized_market

HALF_LIFE = 3  # seasons, fixed before replay


def recency_weights(seasons):
    years = seasons.str[:4].astype(int)
    return np.exp2((years - years.max()) / HALF_LIFE).to_numpy()


def appearances(frame):
    """Average of both teams' match numbers at kickoff, across all fixtures."""
    counts, result = {}, []
    for r in frame.itertuples():
        teams = [(r.Season, r.HomeTeam), (r.Season, r.AwayTeam)]
        for key in teams:
            counts[key] = counts.get(key, 0) + 1
        result.append(sum(counts[k] for k in teams) / 2)
    return result


def candidate_rates(train, test, columns, recent=False):
    # Both normalization and regression are learned only on available training observations.
    if not recent:
        return goals.predict_rates(goals.fit_rates(train, columns), test)
    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import StandardScaler

    weights = recency_weights(train.Season)
    scale = StandardScaler().fit(train[columns], sample_weight=weights)
    inputs = scale.transform(train[columns])
    targets = scale.transform(test[columns])
    return np.column_stack([PoissonRegressor(alpha=.1).fit(inputs, train[y], sample_weight=weights)
                            .predict(targets) for y in ("FTHG", "FTAG")])


def challengers(train, test, *, locked=False):
    if train.empty or train.Season.max() >= test.Season.min():
        raise ValueError("Training must use earlier seasons only")
    if pd.to_datetime(train.result_available_utc, utc=True).max() >= pd.to_datetime(test.cutoff_utc, utc=True).min():
        raise ValueError("Training data overlaps prediction cutoff")
    specs = {"elo": ["Elo_Diff"], "elo_proxy": ["Elo_Diff", "Expected_Match_xG"]}
    # Production locks do not contain the opponent-adjusted form inputs.
    if not locked:
        specs["form"] = goals.COLUMNS
        specs["recent_form"] = goals.COLUMNS
        for key in goals.COLUMNS:
            specs["without_" + key] = [c for c in goals.COLUMNS if c != key]
    baseline = train[["FTHG", "FTAG"]].mean().to_numpy()
    results = {"league": score_rows(test, [goals.grid_for(baseline)] * len(test))}
    for name, columns in specs.items():
        rates = candidate_rates(train, test, columns, name == "recent_form")
        results[name] = score_rows(test, [goals.grid_for(pair) for pair in rates])
    return results


def explain(features, expected):
    """Native TreeSHAP on raw multiclass margins and permutation on calibrated outcomes."""
    model = _load_xgb()
    inputs = features[XGB_FEATURE_COLS].reset_index(drop=True)
    if not np.allclose(model.predict_proba(inputs), expected, atol=1e-7, rtol=0):
        raise ValueError("Current XGBoost model cannot reproduce evaluated predictions")
    (classifier,) = model.calibrated_classifiers_
    booster = classifier.estimator.estimator.get_booster()
    matrix = xgb.DMatrix(inputs)
    contributions = booster.predict(matrix, pred_contribs=True)
    margins = booster.predict(matrix, output_margin=True)
    if not np.allclose(contributions.sum(axis=2), margins, atol=1e-5):
        raise ValueError("TreeSHAP margins do not reconcile")
    shap = np.abs(contributions[:, :, :-1]).mean(axis=0)
    actual = 1 + np.sign(features.FTHG - features.FTAG).to_numpy(dtype=int)
    rng = np.random.default_rng(42)
    result = {}
    n = len(inputs)
    base_loss = -np.log(expected[np.arange(n), actual]).mean()
    for j, col in enumerate(inputs):
        copies = pd.concat([inputs] * 20, ignore_index=True)
        copies[col] = np.concatenate([rng.permutation(inputs[col]) for _ in range(20)])
        probs = model.predict_proba(copies).reshape(20, n, 3)
        delta = -np.log(probs[:, np.arange(n), actual]).mean(axis=1) - base_loss
        result[col] = dict(mean_absolute_shap=float(shap[:, j].mean()),
                           by_margin=dict(zip(goals.OUTCOMES, shap[:, j].tolist())),
                           permutation_loss_change=float(delta.mean()))
    return dict(n=n, features=dict(sorted(result.items(), key=lambda kv: -kv[1]["mean_absolute_shap"])))


def production(frame, grids, blended, xgb_probs, clubs):
    rows = score_rows(frame, grids, blended)
    components = {"blend": rows, "xgb": outcome_rows(frame, xgb_probs),
                  "neural": outcome_rows(frame, [goals.outcome_probs(g) for g in grids])}
    report = diagnostics(rows, frame, clubs)
    report["components"] = {k: summarize(v, OUTCOME) for k, v in components.items()}
    report["component_deltas"] = compare(components, "blend", ["outcome_loss"])
    return rows, report


def historical(frame, clubs):
    folds = {}
    for season in sorted(frame.Season.unique())[1:]:
        folds[season] = challengers(frame[frame.Season < season], frame[frame.Season == season])
    models = {k: pd.concat([fold[k] for fold in folds.values()], ignore_index=True)
              for k in next(iter(folds.values()))}
    test = frame[frame.Season.isin(folds)].reset_index(drop=True)
    weights = recency_weights(test.Season)
    quotes = [normalized_market((r.B365A, r.B365D, r.B365H)) for r in test.itertuples()]
    summary = dict(training_only=frame.Season.min(),
                   seasons={s: {k: summarize(g) for k, g in fold.items()} for s, fold in folds.items()},
                   pooled={k: summarize(g) for k, g in models.items()},
                   recent_weighted={k: summarize(g, weights=weights) for k, g in models.items()},
                   paired_vs_form=compare(models, "form"),
                   form=diagnostics(models["form"], test, clubs),
                   market_untimed=market_benchmark(test, {k: models[k] for k in ("form", "elo")}, quotes))

    manifest, holdout, grids, blend, px = deployed_predictions(frame)
    season = manifest["training"]["test_season"]
    rows, report = production(holdout, grids, blend, px, clubs)
    report["season"] = season
    report["xgb_explanation"] = explain(holdout, px)
    # Match the dates of base fitting. Production also uses later calibration and blend seasons.
    base = frame[(frame.Season >= "2016/17") & (frame.Date <= manifest["training"]["train_end"])]
    rates = candidate_rates(base, holdout, goals.COLUMNS)
    fixed = score_rows(holdout, [goals.grid_for(pair) for pair in rates])
    report["base_window_form"] = dict(start=base.Date.min(), end=base.Date.max(), training=len(base),
                                     **summarize(fixed))
    report["paired_vs_production"] = compare({"production": rows, "base_window_form": fixed,
                                              **folds[season]}, "production")
    summary["production_holdout"] = report
    return summary


def trial_comparison(data, locks, production_rows):
    if not data.ledger:
        return {"available": False}
    completed, coverage = settled(data.ledger, data.games.to_dict("records"))
    idx = {mid: i for i, mid in enumerate(locks.match_id)}
    grouped, market = {}, {}
    for record, fixture in completed:
        if fixture["match_id"] not in idx:
            continue
        i = idx[fixture["match_id"]]
        for name, grid in distributions(data.ledger, record).items():
            issued = record["predictions"][name]["probabilities"]
            if not np.allclose(goals.outcome_probs(grid), [issued[k] for k in goals.OUTCOMES], atol=1e-8, rtol=0):
                raise ValueError("Reconstructed trial differs from locked probabilities")
            if name == "market":
                market.setdefault(record["stage"], {})[i] = record["market"]
            else:
                grouped.setdefault(name, {})[i] = grid
    matched = {}
    for name, grids in grouped.items():
        ix = sorted(grids)
        candidate = score_rows(locks.iloc[ix], [grids[i] for i in ix])
        baseline = production_rows.iloc[ix]
        matched[name] = dict(candidate=summarize(candidate), production=summarize(baseline),
                             paired=compare({"production": baseline, name: candidate}, "production"))
    return dict(coverage=coverage, matched=matched,
                market_by_stage={stage: market_benchmark(locks, {"production": production_rows},
                                                         [quotes.get(i) for i in range(len(locks))])
                                 for stage, quotes in market.items()})


def live(data, history, clubs, version):
    played = data.played.rename(columns={"home_team": "HomeTeam", "away_team": "AwayTeam"}).assign(Season=SEASON)
    played["appearance"] = appearances(played)
    locks = data.verified.reset_index(drop=True)
    if locks.empty:
        return {"n": 0}
    features = pd.DataFrame(locks.feature_values.map(json.loads).tolist())
    frame = locks.rename(columns={"match_date": "Date", "home_team": "HomeTeam", "away_team": "AwayTeam",
                                  "home_goals": "FTHG", "away_goals": "FTAG", "locked_at": "cutoff_utc"})
    frame = pd.concat([frame, features], axis=1).assign(Season=SEASON)
    frame["appearance"] = locks.match_id.map(played.set_index("match_id").appearance)
    frame["lead_hours"] = (locks.when - pd.to_datetime(locks.locked_at, utc=True, format="mixed")).dt.total_seconds()/3600
    grids = [predict_scoreline_grid(r.ndc_lambda, r.ndc_mu, r.ndc_rho, max_goals=goals.MAX_GOALS)
             for r in locks.itertuples()]
    blend, px = [locks[[f"{prefix}_{k}_prob" for k in goals.OUTCOMES]].to_numpy(float)
                 for prefix in ("predicted", "xgb")]
    rows, report = production(frame, grids, blend, px, clubs)
    report["through"] = frame.Date.max()
    report["completed"] = len(played)
    report["by_version"] = {v: summarize(rows.loc[g.index]) for v, g in locks.groupby("model_version")}
    current = locks.model_version == version
    if current.any():
        report["approved_xgb_explanation"] = explain(frame[current], px[current])
    quotes = [market_triplet(r) for r in locks.to_dict("records")]
    report["market_timed"] = market_benchmark(frame, {"production": rows},
                                             [p[::-1] if p is not None else None for p in quotes])
    proxies = challengers(history, frame, locked=True)
    report["retrospective"] = {k: summarize(g) for k, g in proxies.items()}
    report["paired_vs_production"] = compare({"production": rows, **proxies}, "production")
    report["trials"] = trial_comparison(data, frame, rows)
    return report


def run(db):
    version = check()
    if not audit(db, snapshot=True)["passed"]:
        raise ValueError("Snapshot audit failed. Resolve integrity issues before scoring.")
    raw = pd.concat([pd.read_csv(path) for path in HISTORY], ignore_index=True)
    history = replay(raw[raw.Season < SEASON], 24, 3)
    if not history.groupby("Season").size().eq(380).all():
        raise ValueError("Incomplete season in historical inputs")
    history["appearance"] = appearances(history)
    clubs = previous_clubs(history)
    data = read_season(db)
    return dict(approved_version=version, promotion="Manual approval required",
                inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HISTORY},
                half_life_seasons=HALF_LIFE, historical=historical(history, clubs),
                live=live(data, history, clubs, version))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(os.getenv("LIVE_DB_PATH", DEFAULT_DB_PATH)))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    report = run(args.db)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "prediction_diagnostics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".md").write_text(render(report))
    print(path)


if __name__ == "__main__":
    main()
