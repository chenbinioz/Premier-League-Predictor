"""Run the candidate forecasting cycle locally or after a scheduled reconciliation."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filelock import FileLock
import pandas as pd
import requests

from scripts import goal_models as goals, form_specialists, boost_trials, target_models, score_calibration
from scripts.advanced_goals import BayesianEngine
from scripts.audit_project import audit
from scripts.check_production import check
from scripts.backtest_models import replay
from scripts.backtest_players import CACHE, FIELDS
from scripts.player_preview import preview
from scripts.shadow_forecasts import HISTORY, MAX_STATE_AGE, read_snapshot, select_targets, write_ledger
from scripts.trial_evaluation import leaderboard, production_scores, locked_outcomes, seal, settled
from scripts.trial_models import INPUTS, distributions, optimise, refit, refit_players
from src.data.player_context import FPL, availability, read, squads
from src.data.state_manager import RESULT_COLUMNS, SEASON, digest

DEFAULT_DB = ROOT / "data/live/epl_2627.db"
TRIAL = ROOT / "data/live/trial"
EMPTY = ("months", "players", "rounds", "forecasts")


def now():
    return datetime.now(timezone.utc)


def closed_rounds(fixtures):
    groups = defaultdict(list)
    for row in fixtures:
        groups[row["gameweek"]].append(row["status"] == "completed")
    return sorted(gw for gw, done in groups.items() if gw is not None and all(done))


def replay_state(fixtures, cutoff):
    raw = pd.concat([pd.read_csv(p) for p in HISTORY], ignore_index=True)
    frame, engine = replay(raw[raw.Season < SEASON], 24, 3, return_engine=True, engine_factory=BayesianEngine)
    engine.start_season(SEASON, {r[k] for r in fixtures for k in ("home_team", "away_team")})
    for row in fixtures:
        if row["status"] != "completed":
            continue
        if not row["result_observed_at"] or datetime.fromisoformat(row["result_observed_at"]) > cutoff:
            raise ValueError("Result unavailable at cutoff")
        obs = {field: row[col] for field, col in RESULT_COLUMNS.items()}
        engine.observe(dict(obs, home_team=row["home_team"], away_team=row["away_team"]))
    return frame, engine


def lock(state, row, stage, inputs, month, round_id, observed, cutoff, lineup=None, *,
         boost=None, target=None, calibration=None):
    key = f"{SEASON}:{row['match_id']}:{stage}"
    if key in state["forecasts"]:
        return False
    market = None if stage in ("target", "score") else goals.live_market(row, cutoff)
    record = dict(stage=stage, match_id=row["match_id"], home=row["home_team"], away=row["away_team"],
                  kickoff=row["kickoff_at"], state_at=observed, cutoff=cutoff.isoformat(),
                  month=month, round_id=round_id, inputs=inputs, lineup=lineup, market=market,
                  quote_at=row.get("odds_observed_at") if market else None)
    if stage == "target":
        if target is None:
            raise ValueError("Missing trial model bundle")
        record["target"] = target_models.snapshot(target, inputs)
    elif form_specialists.VERSION in state.get("specialists", {}):
        record["specialist"] = form_specialists.VERSION
    if stage == "score":
        if calibration is None or "specialist" not in record:
            raise ValueError("Score calibration requires league history and a form reference")
        record["calibration"] = calibration
    if boost is not None:
        if stage != "early" or "specialist" not in record:
            raise ValueError("Boosted forecasts require an early form reference")
        bundle, features = boost
        form = distributions(state, record)["early_form"]
        record["boost"] = boost_trials.forecast(bundle, features, form)
    record["predictions"] = {
        name: dict(probabilities=dict(zip(goals.OUTCOMES, goals.outcome_probs(grid).tolist())),
                   top_three=goals.top_scores(grid)) for name, grid in distributions(state, record).items()
    }
    issued = now()
    if issued >= datetime.fromisoformat(row["kickoff_at"]):
        return False
    record["issued"] = issued.isoformat()
    state["forecasts"][key] = seal(record)
    return True


def rating_report(engine, cutoff, player_data):
    teams = {}
    for club, (attack, defence) in engine.effects.items():
        teams[club] = dict(attack=attack[0], concession=defence[0], dynamic=engine.ratings[club],
                           elo=engine.teams[club]["elo"])
    return dict(as_of=cutoff.isoformat(), teams=teams, players=player_data)


def player_ratings():
    bootstrap = read(f"{FPL}/bootstrap-static/")
    matches = read(f"{FPL}/fixtures/")
    cutoff = now()
    histories, people, _, skipped = squads(bootstrap, matches, CACHE, cutoff, FIELDS, delay=timedelta())
    ratings = {team: {str(pid): dict(name=people[pid]["web_name"],
                                      status=people[pid]["status"], chance=availability(people[pid]), **stats)
                      for pid, stats in squad.ratings(cutoff).items()} for team, squad in histories.items()}
    return dict(observed_at=cutoff.isoformat(), skipped=skipped, clubs=ratings)


def cycle(db, folder, mode, *, offline=False, preview_dir=None):
    version = check()
    path = folder / "ledger.json"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        state = json.loads(path.read_text()) if path.exists() else {key: {} for key in EMPTY}
        if mode != "evaluate":
            report = audit(db)
            if not report["passed"]:
                raise ValueError(report["findings"])
        fixtures, latest = read_snapshot(db)
        completed, _ = settled(state, fixtures)
        errors = []
        if mode != "evaluate":
            cutoff = now()
            if (not latest or latest["status"] != "ok" or
                    not cutoff - MAX_STATE_AGE <= datetime.fromisoformat(latest["observed_at"]) <= cutoff):
                raise ValueError("A fresh reconciliation is required")
            month = cutoff.strftime("%Y-%m")
            closed = closed_rounds(fixtures)
            results = [(r["match_id"], r["gameweek"], r["home_goals"], r["away_goals"])
                       for r in fixtures if r["gameweek"] in closed]
            round_id = f"{len(closed):02d}-" + digest(results)[:12]
            if mode != "lineup":
                frame, engine = replay_state(fixtures, cutoff)
                # Freeze this season's historical reference independently of monthly live refits.
                bundles = state.setdefault("specialists", {})
                if form_specialists.VERSION not in bundles:
                    if not (pd.to_datetime(frame.result_available_utc, utc=True) < cutoff).all():
                        raise ValueError("Specialist training overlaps forecast cutoff")
                    model = form_specialists.fit(frame)
                    bundles[form_specialists.VERSION] = seal(dict(model, fitted_at=now().isoformat()))
                if month not in state["months"]:
                    model = refit(frame, completed)
                    state["months"][month] = seal(dict(model, fitted_at=now().isoformat()))
                if round_id not in state["rounds"]:
                    fit = optimise(frame, completed, state["months"], closed)
                    state["rounds"][round_id] = seal(dict(fit, fitted_at=now().isoformat()))
                targets = select_targets(fixtures, {}, cutoff) if mode == "daily" else []
                new_early = any(t[0] + ":early" not in state["forecasts"] for t in targets)
                new_target = any(t[0] + ":target" not in state["forecasts"] for t in targets)
                new_score = any(t[0] + ":score" not in state["forecasts"] for t in targets)
                if new_score:
                    history = score_calibration.live_history(frame, fixtures, cutoff)
                    outcomes = locked_outcomes(db, fixtures, cutoff, version)
                bundle = boost_trials.active() if new_early else None
                target = target_models.active() if new_target else None
                for _, row, _ in targets:
                    teams = row["home_team"], row["away_team"]
                    features = {**engine.features(*teams, row["match_date"]),
                                **engine.challenger_features(*teams)}
                    lock(state, row, "early", {k: features[k] for k in INPUTS}, month,
                         round_id, latest["observed_at"], cutoff,
                         boost=(bundle, features) if bundle else None)
                    if target:
                        lock(state, row, "target", {k: features[k] for k in target_models.INPUTS},
                             month, None, latest["observed_at"], cutoff, target=target)
                    if new_score:
                        lock(state, row, "score", {k: features[k] for k in goals.COLUMNS},
                             month, None, latest["observed_at"], cutoff,
                             calibration=dict(history, production=outcomes.get(row["match_id"])))
                players = None
                if not offline:
                    try:
                        players = player_ratings()
                        if month not in state["players"]:
                            live = [dict(r["inputs"], FTHG=f["home_goals"], FTAG=f["away_goals"])
                                    for r, f in completed if r["stage"] == "projected"]
                            params = refit_players(frame, live)
                            state["players"][month] = seal(dict(params, fitted_at=now().isoformat()))
                    except (requests.RequestException, ValueError, KeyError) as exc:
                        errors.append(str(exc))
                ratings = folder / "ratings.json"
                if players is None and ratings.exists():
                    players = json.loads(ratings.read_text()).get("players")
                write_ledger(ratings, rating_report(engine, cutoff, players))
            if not offline and mode != "results":
                if month not in state["players"]:
                    errors.append("Monthly player model unavailable")
                else:
                    try:
                        data = preview(db, mode == "lineup", params=state["players"][month]["rates"])
                        if preview_dir and data.get("forecasts"):
                            stamp = now().strftime("%Y%m%dT%H%M%S")
                            write_ledger(preview_dir / f"players_{stamp}.json", data)
                        lookup = {f"{SEASON}:{r['match_id']}": r for r in fixtures}
                        for key, item in data.get("forecasts", {}).items():
                            row = lookup[key]
                            if (row["home_team"], row["away_team"], datetime.fromisoformat(row["kickoff_at"])) != (
                                    item["home"], item["away"], datetime.fromisoformat(item["kickoff"])):
                                raise ValueError("Fixture changed while generating lineup")
                            xi = {team: [p["id"] for p in info["xi"]] for team, info in item["teams"].items()}
                            lock(state, row, item["lineup"], item["inputs"], month, None,
                                 latest["observed_at"], datetime.fromisoformat(data["cutoff"]), xi)
                    except (requests.RequestException, ValueError, KeyError) as exc:
                        errors.append(str(exc))
        board = leaderboard(state, fixtures, production_scores(db, fixtures))
        board["approved_version"] = version
        if mode == "evaluate" and (folder / "leaderboard.json").exists():
            errors = json.loads((folder / "leaderboard.json").read_text())["feed_errors"]
        board["feed_errors"] = errors
        if mode != "evaluate":
            write_ledger(path, state)
        write_ledger(folder / "leaderboard.json", board)
        return board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("daily", "results", "lineup", "evaluate"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--folder", type=Path, default=TRIAL)
    parser.add_argument("--preview-dir", type=Path, help="Save complete optional player context reports")
    parser.add_argument("--offline", action="store_true", help="Skip player feeds")
    parser.add_argument("--reconcile", action="store_true", help="Fetch and apply live results before this run")
    parser.add_argument("--approved-forecasts", action="store_true",
                        help="Also lock the approved production gameweek using the existing prediction runner")
    args = parser.parse_args()
    check()
    if args.approved_forecasts and args.mode != "daily":
        parser.error("Production forecasts are available only in the daily run")
    if args.reconcile:
        if args.offline or args.mode not in ("daily", "results"):
            parser.error("Reconciliation is available for online daily and results runs")
        from scripts.update_live_state import reconcile
        reconcile(args.db)
    if args.approved_forecasts:
        from scripts.predict_next_gameweek import get_auto_gameweek, predict_gameweek
        if not audit(args.db)["passed"]:
            raise ValueError("Pre-forecast audit failed")
        gw = get_auto_gameweek(args.db)
        if gw is not None:
            predict_gameweek(gw, args.db)
    board = cycle(args.db, args.folder, args.mode, offline=args.offline, preview_dir=args.preview_dir)
    print(json.dumps(board, indent=2))
    for error in board["feed_errors"]:
        print(f"::warning::Optional player feed failed: {error}", file=sys.stderr)
    for name, metrics in board["overall"].items():
        if metrics["monitor"]["status"] == "review":
            print(f"::warning::Review recent deterioration for {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
