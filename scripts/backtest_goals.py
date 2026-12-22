"""Walk forward by season and score both outcomes and exact scores."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts import goal_models as goals
from scripts.backtest_models import DEFAULT_SEASONS, paired_loss, replay
from scripts.shadow_forecasts import HISTORY
from src.features.prematch import normalized_market


def fold(train, test):
    baseline = train[["FTHG", "FTAG"]].mean().to_numpy()
    rates = {"league": np.tile(baseline, (len(test), 1)),
             "elo": goals.predict_rates(goals.fit_rates(train, ["Elo_Diff"]), test),
             "form": goals.predict_rates(goals.fit_rates(train), test)}
    # Estimate a multiplicative correction using only the last completed season.
    previous = train.Season.max()
    calibration = train[train.Season == previous]
    early = train[train.Season < previous]
    estimates = goals.predict_rates(goals.fit_rates(early), calibration)
    scale = calibration[["FTHG", "FTAG"]].sum().to_numpy() / estimates.sum(axis=0)
    rates["form_calibrated"] = rates["form"] * scale
    for i, row in enumerate(test.itertuples()):
        market = normalized_market((row.B365A, row.B365D, row.B365H))
        for name in [*rates, "market_untimed"]:
            if name == "market_untimed" and market is None:
                continue
            target = market if name == "market_untimed" else None
            pair = rates["form" if target else name][i]
            grid = goals.grid_for(pair, target)
            yield dict(Season=row.Season, Date=row.Date, HomeTeam=row.HomeTeam, AwayTeam=row.AwayTeam,
                       cutoff=row.cutoff_utc, estimated=row.kickoff_estimated, model=name,
                       FTHG=row.FTHG, FTAG=row.FTAG, covered=market is not None,
                       home_rate=pair[0], away_rate=pair[1],
                       **dict(zip(goals.OUTCOMES, goals.outcome_probs(grid))),
                       **goals.metrics(grid, int(row.FTHG), int(row.FTAG)))


def scores(frame):
    return {name: goals.summarize(group.loc[:, "accuracy":])
            for name, group in frame.groupby("model")}


def deployed_predictions(frame):
    """Score the frozen bundle on identical replay features for its test season."""
    import torch
    from scripts.predict_next_gameweek import _load_ndc, _load_xgb, model_manifest, XGB_FEATURE_COLS
    from models.neural_dixon_coles import predict_scoreline_grid

    manifest = model_manifest()
    training = manifest["training"]
    test = frame[frame.Season == training["test_season"]]
    neural, scaler, names = _load_ndc()
    with torch.no_grad():
        values = torch.tensor(scaler.transform(test[names]), dtype=torch.float32)
        params = np.column_stack([x.numpy().ravel() for x in neural(values)])
    xgb = _load_xgb().predict_proba(test[XGB_FEATURE_COLS])
    grids, blends = [], []
    for rates, px in zip(params, xgb, strict=True):
        grid = predict_scoreline_grid(*rates, max_goals=goals.MAX_GOALS)
        pn = goals.outcome_probs(grid)
        blend = training["ndc_weight"] * pn + training["xgb_weight"] * px
        grids.append(grid)
        blends.append(blend)
    return manifest, test, grids, np.asarray(blends), xgb


def deployed_test(frame):
    manifest, test, grids, blends, _ = deployed_predictions(frame)
    training = manifest["training"]
    records = [goals.metrics(grid, int(row.FTHG), int(row.FTAG), outcome=blend)
               for row, grid, blend in zip(test.itertuples(), grids, blends, strict=True)]
    return {"version": manifest["model_version"], "season": training["test_season"],
            "blend_outcomes_neural_scores": goals.summarize(records)}


def evaluate(frame, seasons=DEFAULT_SEASONS):
    rows, folds = [], {}
    for season in seasons:
        test = frame[frame.Season == season]
        train = frame[frame.Season < season]
        first = pd.to_datetime(test.cutoff_utc, utc=True).min()
        train = train[pd.to_datetime(train.result_available_utc, utc=True) < first]
        if test.empty or train.Season.nunique() < 2:
            raise ValueError(f"Missing training, calibration or test season for {season}")
        details = pd.DataFrame(fold(train, test))
        folds[season] = {"training": len(train), "train_end": train.Date.max(),
                         "matches": len(test), "scores": scores(details)}
        rows.append(details)
    all_rows = pd.concat(rows, ignore_index=True)
    independent = all_rows[all_rows.model != "market_untimed"]
    intervals = {metric: paired_loss(independent.assign(match_log_loss=independent[metric]), "elo")
                 for metric in ("outcome_loss", "score_loss", "joint_objective")}
    return all_rows, {"version": goals.VERSION, "folds": folds, "independent": scores(independent),
                      "paired_vs_elo": intervals, "matched_untimed": scores(all_rows[all_rows.covered])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    raw = pd.concat([pd.read_csv(path) for path in HISTORY], ignore_index=True)
    frame = replay(raw[raw.Season <= DEFAULT_SEASONS[-1]], 24, 3)
    rows, report = evaluate(frame)
    report["deployed_test"] = deployed_test(frame)
    report.update(horizon_hours=24, result_lag_hours=3,
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HISTORY})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "goal_forecasts.csv", index=False)
    (args.output_dir / "goal_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["independent"], indent=2))


if __name__ == "__main__":
    main()
