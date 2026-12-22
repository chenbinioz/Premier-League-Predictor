"""Score calibration experiments on chronological form forecasts and the approved test season."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts import boost_search as search, goal_models as goals, score_calibration as cal
from scripts.backtest_goals import deployed_predictions
from scripts.boost_ensemble import reconcile
from scripts.check_production import check
from src.diagnostics import compare, score_rows, summarize
from src.score_calibration_report import render

TEST = ("2023/24", "2024/25", "2025/26")


def assess(frame, forecasts, reference, probabilities=None):
    reports, rows = {}, {}
    home, away = frame.FTHG.to_numpy(int), frame.FTAG.to_numpy(int)
    high = home + away >= 4
    for name, grids in forecasts.items():
        data = score_rows(frame, grids, probabilities)
        p_high = grids[:, cal.TOTAL >= 4].sum(axis=1)
        p_first = grids.max(axis=(1, 2))
        data["score_brier"] = 1 + (grids ** 2).sum(axis=(1, 2)) - 2 * grids[np.arange(len(frame)), home, away]
        data["high_brier"] = (p_high - high) ** 2
        rows[name] = data
        reports[name] = dict(**summarize(data), events=cal.diagnostics(grids, home, away),
                             score_brier=float(data.score_brier.mean()), first_probability=float(p_first.mean()),
                             first_bands=cal.reliability(p_first, data.exact.to_numpy(), [.09, .11, .13, .15]),
                             high_bands=cal.reliability(p_high, high, [.2, .3, .4, .5]))
    return dict(scores=reports, paired=compare(rows, reference,
                                              ["score_loss", "score_brier", "high_brier", "exact", "top3"]))


def replay(frame):
    # The first season seeds form. Store later out-of-season grids for the next fit.
    past, labels, frames, outputs = [], [], [], []
    for season in sorted(frame.Season.unique())[1:]:
        train, test = search.split(frame, season)
        base = search.form_grids(train, test)
        if season in TEST:
            power, ratios = cal.fit_shape(np.concatenate(past), np.concatenate(labels))
            outcomes = [goals.outcome_probs(g) for g in base]
            factors, tail = cal.historical_factors(train, test)
            outputs.append(dict(form=base, season=cal.adjust(base, factors),
                                tail=cal.adjust(base, tail, tail_only=True),
                                temperature=reconcile(base ** power, outcomes),
                                cells=reconcile(base * ratios, outcomes)))
            frames.append(test)
        past.append(base)
        labels.append(test[["FTHG", "FTAG"]].to_numpy(int))
    if tuple(f.Season.iloc[0] for f in frames) != TEST:
        raise ValueError("Incomplete calibration evaluation")
    return frames, outputs


def run(frame):
    version = check()
    frames, outputs = replay(frame)
    pooled = pd.concat(frames, ignore_index=True)
    grids = {k: np.concatenate([o[k] for o in outputs]) for k in outputs[0]}
    report = dict(version=cal.VERSION, prior=cal.PRIOR_MATCHES, approved=version,
                  evaluation=assess(pooled, grids, "form"),
                  seasons={s: assess(f, g, "form") for s, f, g in zip(TEST, frames, outputs, strict=True)})
    # Use the approved model only on its own test season. Keep its headline probabilities fixed.
    manifest, test, raw, blend, _ = deployed_predictions(frame)
    season = manifest["training"]["test_season"]
    i = TEST.index(season)
    if not test.equals(frames[i]) or manifest["model_version"] != version:
        raise ValueError("Mismatched production comparison")
    raw = np.asarray(raw)
    candidates = dict(production=raw, reconciled=reconcile(raw, blend))
    for name in ("form", "season", "tail"):
        candidates[name] = reconcile(outputs[i][name], blend)
    report["production"] = dict(season=season, **assess(test, candidates, "production", blend))
    return report


if __name__ == "__main__":
    report = run(search.history())
    path = ROOT / "reports/score_calibration.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".md").write_text(render(report))
    print(path)
