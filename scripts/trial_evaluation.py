"""Score verified production and experimental locks without changing either."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
import sqlite3

import numpy as np
import pandas as pd

from models.neural_dixon_coles import predict_scoreline_grid
from scripts import goal_models as goals, score_calibration
from scripts.trial_models import distributions
from src.data.state_manager import SEASON, digest
from src.evaluation import common_cohort, eligible


def seal(data):
    return {**data, "checksum": digest(data)}


def verify(data):
    if data["checksum"] != digest({k: v for k, v in data.items() if k != "checksum"}):
        raise ValueError("Trial record changed since creation")


def settled(state, fixtures):
    for group in ("months", "players", "rounds"):
        for version in state[group].values():
            verify(version)
    for key, bundle in state.get("specialists", {}).items():
        verify(bundle)
        if bundle["version"] != key:
            raise ValueError("Invalid specialist version")
    by_id = {f["match_id"]: f for f in fixtures}
    completed, pending, changed = [], 0, 0
    for key, record in state["forecasts"].items():
        verify(record)
        stage = record["stage"]
        match_id = record["match_id"]
        if key != f"{SEASON}:{match_id}:{stage}" or stage not in ("early", "projected", "reported", "target", "score"):
            raise ValueError("Invalid trial identity")
        observed, cutoff, issued, kickoff = (
            datetime.fromisoformat(record[k]) for k in ("state_at", "cutoff", "issued", "kickoff"))
        window = timedelta(minutes=90) if stage == "reported" else timedelta(hours=30)
        if not cutoff - timedelta(hours=36) <= observed <= cutoff <= issued < kickoff <= cutoff + window:
            raise ValueError("Invalid trial timing")
        if stage == "score":
            versions = []
            history = record["calibration"]
            latest, production = history["latest_result"], history["production"]
            if (bool(history["matches"]) != bool(latest) or (latest and datetime.fromisoformat(latest) >= cutoff)
                    or (production and datetime.fromisoformat(production["locked_at"]) > cutoff)):
                raise ValueError("Score calibration inputs unavailable at cutoff")
        elif stage == "target":
            versions = [record["target"]]
            if datetime.fromisoformat(record["target"]["fitted_at"]) > cutoff:
                raise ValueError("Target model fitted after forecast cutoff")
        elif stage == "early":
            versions = [state["months"][record["month"]], state["rounds"][record["round_id"]]]
        else:
            versions = [state["players"][record["month"]]]
        if "specialist" in record:
            versions.append(state["specialists"][record["specialist"]])
        if "boost" in record:
            if stage != "early" or "specialist" not in record:
                raise ValueError("Invalid boosted forecast stage")
            versions.append(record["boost"])
        if any(datetime.fromisoformat(v["fitted_at"]) > issued for v in versions):
            raise ValueError("Trial fitted after issuance")
        if stage in ("projected", "reported"):
            xi = record["lineup"]
            if (set(xi) != {record["home"], record["away"]} or
                    any(len(ids) != 11 or len(set(ids)) != 11 for ids in xi.values())):
                raise ValueError("Invalid lineup")
        if record.get("market") is not None:
            quote = datetime.fromisoformat(record["quote_at"])
            if not cutoff - timedelta(hours=24) <= quote <= cutoff:
                raise ValueError("Invalid market timing")
        row = by_id.get(match_id)
        if (row is None or row["schedule_status"] == "postponed" or not row["kickoff_at"] or
                datetime.fromisoformat(row["kickoff_at"]) != kickoff or
                (row["home_team"], row["away_team"]) != (record["home"], record["away"])):
            changed += 1
        elif row["status"] == "completed":
            if not row["result_observed_at"] or datetime.fromisoformat(row["result_observed_at"]) <= kickoff:
                raise ValueError("Unverified result time")
            completed.append((record, row))
        else:
            pending += 1
    return completed, {"locks": len(state["forecasts"]), "completed": len(completed),
                       "pending": pending, "changed": changed}


def locked_outcomes(db, fixtures, cutoff, version):
    """Only reuse approved, eligible predictions already issued by the time of the trial."""
    pending = {r["match_id"]: r for r in fixtures if r["status"] == "pending"}
    result = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute("SELECT * FROM predictions_26_27 WHERE model_version = ?", (version,)):
            game = pending.get(row["match_id"])
            if not game or not eligible({**game, **row}) or datetime.fromisoformat(row["locked_at"]) > cutoff:
                continue
            p = np.array([row[f"predicted_{side}_prob"] for side in goals.OUTCOMES], dtype=float)
            if (p > 0).all() and np.isclose(p.sum(), 1, rtol=0, atol=1e-6):
                result[row["match_id"]] = dict(locked_at=row["locked_at"], version=version,
                                               probabilities=p.tolist())
    return result


def production_scores(db, fixtures):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        predictions = pd.read_sql_query("SELECT * FROM predictions_26_27", conn)
    merged = pd.DataFrame(fixtures).merge(predictions, on="match_id")
    result = {}
    for row in common_cohort(merged, require_market=False).itertuples():
        grid = predict_scoreline_grid(row.ndc_lambda, row.ndc_mu, row.ndc_rho, max_goals=goals.MAX_GOALS)
        outcome = np.array([row.predicted_away_prob, row.predicted_draw_prob, row.predicted_home_prob])
        result[row.match_id] = goals.metrics(grid, int(row.home_goals), int(row.away_goals), outcome=outcome)
    return result


def monitor(records, window=20):
    if len(records) < 2 * window:
        return {"status": "insufficient_history", "needed": 2 * window - len(records)}
    values = [r["joint_objective"] for r in records[-2*window:]]
    delta = float(np.mean(values[window:]) - np.mean(values[:window]))
    return {"status": "review" if delta > .05 else "ok", "joint_loss_change": delta}


def leaderboard(state, fixtures, production):
    completed, counts = settled(state, fixtures)
    order = {r["match_id"]: r["kickoff_at"] or r["match_date"] for r in fixtures}
    scores = defaultdict(dict)
    calibration = defaultdict(list)
    if production:
        scores["production"] = production
    for record, fixture in completed:
        for name, grid in distributions(state, record).items():
            p = [record["predictions"][name]["probabilities"][k]
                 for k in goals.OUTCOMES]
            if not np.allclose(p, goals.outcome_probs(grid), rtol=0, atol=1e-8):
                raise ValueError("Replayed trial disagrees with lock")
            if record["stage"] == "score":
                calibration[name].append((grid, fixture["home_goals"], fixture["away_goals"]))
            if name == "market":
                name = record["stage"] + "_market"
            scores[name][fixture["match_id"]] = goals.metrics(grid, fixture["home_goals"], fixture["away_goals"])
    overall, matched = {}, {}
    for name, values in scores.items():
        ordered = [values[k] for k in sorted(values, key=order.get)]
        overall[name] = dict(**goals.summarize(ordered), monitor=monitor(ordered))
        if name != "production":
            keys = sorted(set(values) & set(production))
            matched[name] = dict(candidate=goals.summarize([values[k] for k in keys]),
                                 production=goals.summarize([production[k] for k in keys]))
    # Match the stage as well as the fixture to isolate incremental information.
    comparisons, season_comparisons = {}, {}
    for name, values in scores.items():
        stage, _, variant = name.partition("_")
        if stage == "score":
            if variant in ("form", "blend_form"):
                continue
            prefix = "score_blend_" if variant.startswith("blend_") else "score_"
            baseline = scores[prefix + "form"]
            if variant.removeprefix("blend_") in ("separate", "carry", "mixed"):
                control = scores[prefix + "season"]
                shared = sorted(set(values) & set(control))
                season_comparisons[name] = dict(candidate=goals.summarize([values[i] for i in shared]),
                                                season=goals.summarize([control[i] for i in shared]))
        elif stage == "target":
            if variant == "market" or variant.startswith("form_"):
                continue
            baseline = scores["target_form_" + variant.rsplit("_", 1)[-1]]
        else:
            if stage == "ml":
                stage = "early"
            elif variant not in ("levels", "totals", "draws", "blend"):
                continue
            baseline = scores[stage + "_form"]
        ids = sorted(set(values) & set(baseline))
        comparisons[name] = dict(candidate=goals.summarize([values[i] for i in ids]),
                                 form=goals.summarize([baseline[i] for i in ids]))
    events = {}
    for name, forecasts in calibration.items():
        grids, home, away = zip(*forecasts, strict=True)
        events[name] = score_calibration.diagnostics(np.stack(grids), np.asarray(home), np.asarray(away))
    return dict(coverage=counts, overall=overall, matched_to_production=matched, score_calibration=events,
                matched_to_form=comparisons, matched_to_season=season_comparisons,
                approval="Manual approval required for production changes",
                trial_months=list(state["months"]), weight_versions=list(state["rounds"]))
