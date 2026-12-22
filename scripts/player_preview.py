"""Collect pre-kickoff squad context and issue experimental player forecasts."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests

from scripts import goal_models as goals
from scripts.form_specialists import LEVELS
from scripts.backtest_players import CACHE, FIELDS
from scripts.shadow_forecasts import MAX_STATE_AGE, generate, read_snapshot, select_targets, write_ledger
from src.data.player_context import (ESPN, FPL, MANAGERS, availability, international, managers,
                                     read, squads, starters, team)
from src.features.players import differences


def club_load(schedule, kickoff, cutoff):
    events = [event for event in schedule["events"]
              if kickoff - timedelta(days=28) <= datetime.fromisoformat(event["date"]) < cutoff
              and event["competitions"][0]["status"]["type"]["completed"]]
    return [{"date": e["date"], "competition": e["league"]["slug"]} for e in events]


def forecast(params, inputs, market):
    rates = [math.exp(p["intercept"] + sum(w * inputs[k] for k, w in p["coefficients"].items()))
             for p in params]
    result = {"rates": rates}
    for name, quote in (("independent", None), ("market", market)):
        if name == "market" and quote is None:
            continue
        grid = goals.grid_for(rates, quote)
        result[name] = dict(probabilities=dict(zip(goals.OUTCOMES, goals.outcome_probs(grid))),
                            top_three=goals.top_scores(grid))
    return result


def lineup_check(home, away, kickoff, players):
    day = kickoff.strftime("%Y%m%d")
    board = read(f"{ESPN}/eng.1/scoreboard?dates={day}")
    for event in board["events"]:
        if datetime.fromisoformat(event["date"]) != kickoff:
            continue
        teams = {s["homeAway"]: team(s["team"]["displayName"])
                 for s in event["competitions"][0]["competitors"]}
        if teams == {"home": home, "away": away}:
            match = read(f"{ESPN}/eng.1/summary?event={event['id']}")
            return starters(match, teams, players, kickoff, datetime.now(timezone.utc))
    return {}


def preview(db, lineup_only=False, *, params=None):
    fixtures, latest = read_snapshot(db)
    now = datetime.now(timezone.utc)
    targets = select_targets(fixtures, {}, now)
    if lineup_only:
        targets = [t for t in targets if t[2] <= now + timedelta(minutes=90)]
    if not targets:
        return {}
    if (not latest or latest["status"] != "ok" or
            not now - MAX_STATE_AGE <= datetime.fromisoformat(latest["observed_at"]) <= now):
        raise ValueError("Refresh match results before issuing player forecasts")
    bootstrap = read(f"{FPL}/bootstrap-static/")
    schedule = read(f"{FPL}/fixtures/")
    if len(schedule) != 380 or not schedule[0]["kickoff_time"].startswith("2026-"):
        raise ValueError("Unexpected FPL season")
    history, people, teams, skipped = squads(bootstrap, schedule, CACHE, now, FIELDS)
    players = {club: {pid: p for pid, p in people.items() if p["team"] == team_id}
               for team_id, club in teams.items()}
    official = {(teams[r["team_h"]], teams[r["team_a"]]): r for r in schedule}
    for _, row, kickoff in targets:
        match = official[row["home_team"], row["away_team"]]
        if match.get("started") or not match["kickoff_time"] or datetime.fromisoformat(match["kickoff_time"]) != kickoff:
            raise ValueError("Reconcile changed FPL schedule before player preview")
    missing = []
    managers_by_team, calendars, intl = {}, {}, {}
    if not lineup_only:
        try:
            page = requests.get(MANAGERS, timeout=(5, 20), headers={
                "User-Agent": "PremierLeaguePredictor/1.0 (local research; Python requests)"})
            page.raise_for_status()
            managers_by_team = managers(page.content)
            if set(managers_by_team) != set(players):
                raise ValueError("Unrecognized manager table")
        except (requests.RequestException, ValueError):
            managers_by_team = {}
            missing.append("managers")
        try:
            clubs = read(f"{ESPN}/eng.1/teams")["sports"][0]["leagues"][0]["teams"]
            for item in clubs:
                label = team(item["team"]["displayName"])
                code = item["team"]["id"]
                try:
                    calendars[label] = read(f"{ESPN}/all/teams/{code}/schedule", CACHE / f"schedule{code}.json", 3600)
                except requests.RequestException:
                    missing.append(label)
        except (requests.RequestException, KeyError):
            missing.append("club schedules")
        intl = international(CACHE, people, now)
    lineups = {}
    for key, row, kickoff in targets:
        if kickoff - now <= timedelta(minutes=90):
            try:
                lineups[key] = lineup_check(row["home_team"], row["away_team"], kickoff, players)
            except (requests.RequestException, KeyError, ValueError):
                missing.append(key)
    cutoff = datetime.now(timezone.utc)
    targets = [t for t in targets if t[2] > cutoff and (not lineup_only or lineups.get(t[0]))]
    if not targets:
        return {}
    if params is None:
        params = json.loads((ROOT / "reports/player_summary.json").read_text())["preview_rates"]
    base = generate(fixtures, targets, cutoff, latest["observed_at"], extra_columns=LEVELS)
    forecasts = {}
    for key, row, kickoff in targets:
        sides = {}
        context = {}
        for club in (row["home_team"], row["away_team"]):
            pool = players[club]
            available = {pid: availability(p) for pid, p in pool.items()}
            squad = history[club]
            if len(squad.history) < 5:
                break
            confirmed = lineups.get(key, {}).get(club)
            if confirmed and not set(confirmed) <= squad.ratings(kickoff).keys():
                break
            side = squad.lineup(kickoff, available, confirmed)
            if not side:
                break
            sides[club] = side
            ratings = squad.ratings(kickoff)
            context[club] = dict(
                manager=managers_by_team.get(club),
                club_matches_28d=club_load(calendars[club], kickoff, cutoff) if club in calendars else None,
                absences=[dict(name=p["web_name"], status=p["status"], chance=available[pid])
                          for pid, p in pool.items() if available[pid] < 1 and pid in ratings],
                xi=[dict(id=k, name=pool[k]["web_name"], **ratings[k],
                         replacement=pool[b]["web_name"] if b else None,
                         replacement_gap=ratings[k]["strength"] - ratings[b]["strength"] if b else None)
                    for k, b in side["replacements"].items()])
        if len(sides) != 2:
            missing.append(key)
            continue
        inputs = {**base[key]["features"], **differences(sides[row["home_team"]], sides[row["away_team"]])}
        market = goals.live_market(row, cutoff)
        prediction = forecast(params, inputs, market)
        issued = datetime.now(timezone.utc)
        if issued < kickoff:
            forecasts[key] = dict(kickoff=kickoff.isoformat(), issued_at=issued.isoformat(),
                                  lineup="reported" if lineups.get(key) else "projected",
                                  home=row["home_team"], away=row["away_team"], teams=context,
                                  inputs=inputs, odds_observed_at=row["odds_observed_at"] if market else None,
                                  **prediction)
    return dict(cutoff=cutoff.isoformat(), managers=managers_by_team, skipped_team_matches=skipped, missing=missing,
                international=intl, forecasts=forecasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data/live/epl_2627.db")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lineup-only", action="store_true")
    args = parser.parse_args()
    report = preview(args.db, args.lineup_only)
    if report.get("forecasts"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        write_ledger(args.output_dir / f"players_{stamp}.json", report)
    print(f"Experimental forecasts issued: {len(report.get('forecasts', {}))}")
