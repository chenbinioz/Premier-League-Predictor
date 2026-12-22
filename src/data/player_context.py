"""Optional ESPN competition records, FPL player histories and manager snapshots."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import re
import unicodedata

from bs4 import BeautifulSoup
import requests

from src.data.live_fetchers import normalize_team_name
from src.features.players import Squad, POSITIONS

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer"
FPL = "https://fantasy.premierleague.com/api"
MANAGERS = "https://en.wikipedia.org/wiki/2026%E2%80%9327_Premier_League"


def team(name):
    return normalize_team_name("Bournemouth" if name == "AFC Bournemouth" else name)


def read(url, path=None, age=None):
    if path and path.exists() and (age is None or
            datetime.now(timezone.utc).timestamp() - path.stat().st_mtime < age):
        return json.loads(path.read_text())
    response = requests.get(url, timeout=(5, 20))
    response.raise_for_status()
    data = response.json()
    if path:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))
    return data


def managers(html):
    soup = BeautifulSoup(html, "html.parser")
    for ref in soup.select("sup"):
        ref.decompose()
    current, changes = {}, {}
    for table in soup.select("table"):
        rows = [[cell.get_text(" ", strip=True) for cell in row.select("th,td")] for row in table.select("tr")]
        if not rows:
            continue
        if rows[0][:2] == ["Team", "Manager"]:
            current = {team(row[0]): row[1] for row in rows[1:] if len(row) >= 2}
        if rows[0][:2] == ["Team", "Outgoing manager"]:
            for row in rows[1:]:
                if len(row) >= 4:
                    changes[team(row[0])] = (row[-2], row[-1])
    return {club: {"name": name, "appointment": changes[club][1]
                   if club in changes and changes[club][0] == name else None}
            for club, name in current.items()}


def availability(player):
    if player["status"] in {"i", "s", "u", "n"} or player.get("removed"):
        return 0.
    chance = player.get("chance_of_playing_next_round")
    return chance / 100 if chance is not None else (.5 if player["status"] == "d" else 1.)


def squads(bootstrap, fixtures, cache, cutoff, fields, *, delay=timedelta(hours=24)):
    teams = {r["id"]: team(r["name"]) for r in bootstrap["teams"]}
    people = {p["id"]: p for p in bootstrap["elements"] if p["element_type"] in range(1, 5)}
    completed = {f["id"]: f for f in fixtures if f["finished"] and f["event"]}
    rounds = defaultdict(list)
    for match in completed.values():
        rounds[match["event"]].append(match)
    history = defaultdict(Squad)
    skipped = []
    games = []
    for gw, matches in sorted(rounds.items()):
        last = max(datetime.fromisoformat(f["kickoff_time"]) for f in matches)
        age = 0 if cutoff - last < timedelta(days=2) else None
        data = read(f"{FPL}/event/{gw}/live/", cache / f"gw{gw}.json", age)
        grouped = defaultdict(list)
        for entry in data["elements"]:
            p = people.get(entry["id"])
            if not p or not (entry["stats"]["minutes"] or entry["stats"]["starts"]):
                continue
            # Round totals cannot be split safely across double gameweeks.
            if len(entry["explain"]) != 1:
                continue
            fixture = entry["explain"][0]["fixture"]
            grouped[fixture, p["team"]].append(dict(id=p["id"], pos=POSITIONS[p["element_type"]-1],
                                                    **{k: float(entry["stats"][k]) for k in fields}))
        for f in matches:
            when = datetime.fromisoformat(f["kickoff_time"])
            if when + delay > cutoff:
                continue
            for side in ("team_h", "team_a"):
                players = grouped[f["id"], f[side]]
                if sum(p["starts"] for p in players) != 11:
                    skipped.append([f["id"], teams[f[side]]])
                    continue
                games.append((when, teams[f[side]], players))
    for when, club, players in sorted(games):
        history[club].observe(when, players)
    return history, people, teams, skipped


def key(name):
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", plain.lower())


def resolve(athlete, people, *, club_only=False):
    names = {key(athlete.get(k, "")) for k in ("fullName", "displayName")} - {""}
    matches = [pid for pid, p in people.items()
               if names & {key(p["first_name"] + " " + p["second_name"]), key(p["web_name"])}]
    if not matches:
        # Match shortened two-part names only inside a known club squad.
        def tokens(name):
            return {key(token) for token in name.split() if key(token)}

        short = tokens(athlete.get("displayName", ""))
        if len(short) >= 2 and club_only:
            matches = [pid for pid, p in people.items()
                       if short <= tokens(p["first_name"] + " " + p["second_name"])]
    return matches[0] if len(matches) == 1 else None


def starters(summary, clubs, players, kickoff, observed):
    event = summary["header"]["competitions"][0]
    if (datetime.fromisoformat(event["date"]) != kickoff or not observed < kickoff
            or event["status"]["type"]["state"] != "pre"):
        return {}
    result = {}
    for side in summary.get("rosters", []):
        club = team(side["team"]["displayName"])
        if club != clubs.get(side["homeAway"]):
            return {}
        ids = [resolve(r["athlete"], players[club], club_only=True) for r in side.get("roster", []) if r.get("starter")]
        if None in ids or len(set(ids)) != 11 or len(ids) != 11:
            return {}
        result[club] = ids
    return result if len(result) == 2 else {}


def international(cache, people, cutoff):
    """Count positively identified senior international appearances only."""
    games, missing, apps = set(), [], defaultdict(list)
    for offset in range(29):
        stamp = (cutoff - timedelta(days=offset)).strftime("%Y%m%d")
        try:
            board = read(f"{ESPN}/all/scoreboard?dates={stamp}&limit=300",
                         cache / f"intl{stamp}.json", 3600 if offset < 2 else None)
            for e in board["events"]:
                match = e["competitions"][0]
                note = match.get("altGameNote", "")
                if (not match["status"]["type"]["completed"] or
                        not all("/countries/" in c["team"].get("logo", "") for c in match["competitors"])
                        or re.search(r"women|wwcq|w championship|\bu-?\d\d\b", note+" "+e["name"], re.I)):
                    continue
                when = datetime.fromisoformat(e["date"])
                if not cutoff - timedelta(days=28) <= when < cutoff or e["id"] in games:
                    continue
                summary = read(f"{ESPN}/all/summary?event={e['id']}", cache / f"match{e['id']}.json")
                games.add(e["id"])
                for side in summary.get("rosters", []):
                    for r in side.get("roster", []):
                        if r.get("starter") or r.get("subbedIn"):
                            pid = resolve(r["athlete"], people)
                            if pid:
                                apps[pid].append({"match": e["name"], "date": e["date"]})
        except (requests.RequestException, KeyError, ValueError):
            missing.append(stamp)
    return dict(matches_checked=len(games), incomplete_dates=missing, appearances=apps)
