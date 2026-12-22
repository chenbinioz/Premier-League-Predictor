"""Fetch only missing EPL files and reconcile events with independent match results."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from src.data.live_fetchers import normalize_team_name, _normalise_date
from scripts.backtest_xg import read_archive, ARCHIVE

CACHE = ROOT / "data/backtest/events"
PINS = CACHE.parent / "event_hashes.json"
XGT = "https://www.xgtables.io/history/"
EARLY = ("https://raw.githubusercontent.com/douglasbc/scraping-understat-dataset/"
         "87960c218d873b63daabdd851e93adbecab77faa/datasets/epl/")


def club(s):
    return "QPR" if s == "Queens Park Rangers" else normalize_team_name(s)


def source(name):
    if name.startswith("shots_epl"):
        return EARLY + name
    if "_" not in name:
        return f"https://www.football-data.co.uk/mmz4281/{name[:4]}/E0.csv"
    return XGT + "epl/" + name.replace("_", "/", 1)


def download(name, expected, root=CACHE):
    path = root / name
    if expected and path.exists():
        data = path.read_bytes()
    else:
        r = requests.get(source(name), timeout=(5, 60))
        r.raise_for_status()
        data = r.content
    sha = hashlib.sha256(data).hexdigest()
    if expected and sha != expected:
        raise ValueError(f"Archive checksum changed for {name}")
    if not expected or not path.exists():
        root.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=root) as temp:
            tmp = Path(temp) / name
            tmp.write_bytes(data)
            tmp.replace(path)
    return sha


def sync(refresh=False):
    pins = json.loads(PINS.read_text())
    for name, expected in pins.items():
        download(name, expected)
    if refresh:
        r = requests.get(XGT + "index.json", timeout=(5, 30))
        r.raise_for_status()
        for item in r.json()["seasons"]:
            if item["league"] != "epl" or item["fixtures"] != 380 or item["maps"] != 380:
                continue
            year = int(item["season"])
            for kind in ("fixtures", "shots", "appearances"):
                name = f"{year}_{kind}.csv"
                if name not in pins:
                    pins[name] = download(name, None)
            if year >= 2026:
                results = f"{year%100:02}{(year+1)%100:02}.csv"
                if results not in pins:
                    pins[results] = download(results, None)
            fixtures, shots, _ = season_data(year)
            if len(shots) != item["shots"] or len(fixtures) != 380:
                raise ValueError(f"Incomplete coverage for {year}")
        # Never accept a new hash until the new season agrees with independent results.
        observations(history(pins))
        with TemporaryDirectory(dir=PINS.parent) as temp:
            path = Path(temp) / PINS.name
            path.write_text(json.dumps(pins, sort_keys=True, indent=2) + "\n")
            path.replace(PINS)


def history(pins=None):
    pins = pins or json.loads(PINS.read_text())
    years = sorted(int(name[:4]) for name in pins if name.endswith("_fixtures.csv"))
    if years != list(range(2017, max(years)+1)):
        raise ValueError("Missing event season")
    frames = []
    for year in (14, 15, *[y % 100 for y in years if y >= 2026]):
        frame = pd.read_csv(CACHE / f"{year}{year+1}.csv", encoding="latin1").dropna(how="all")
        frames.append(frame.assign(Season=f"20{year}/{year+1}"))
    raw = pd.read_csv(ROOT / "data/raw/epl_10_seasons_raw.csv")
    combined = pd.concat([*frames, raw[raw.Season.between("2016/17","2025/26")]], ignore_index=True)
    combined["Date"] = combined.Date.map(_normalise_date)
    complete = combined.groupby("Season").FTHG.count()
    if len(complete) != len(years)+3 or not complete.eq(380).all() or combined.FTAG.isna().any():
        raise ValueError("Incomplete independent match results")
    return combined.sort_values(["Season","Date","HomeTeam"]).reset_index(drop=True)


def season_data(year):
    if year < 2017:
        s = pd.read_csv(CACHE / f"shots_epl_{year%100}-{year%100+1}.csv").rename(columns={
            "match_id":"fixture_id", "id":"shot_id", "X":"x", "Y":"y", "xG":"understat_xg",
            "lastAction":"last_action", "h_a":"side"})
        f = s[["fixture_id", "h_team", "a_team", "h_goals", "a_goals", "date"]].drop_duplicates()
        f = f.rename(columns={"h_team":"home", "a_team":"away"})
        f["score"] = f.h_goals.astype(int).astype(str) + "-" + f.a_goals.astype(int).astype(str)
        f["date"] = f.date.str[:10]
        a = None
    else:
        f, s, a = [pd.read_csv(CACHE / f"{year}_{kind}.csv") for kind in ("fixtures", "shots", "appearances")]
        if any(not (g.provider.eq("Understat") & g.competition.eq("epl") & g.season.eq(year)).all()
               for g in (f, s, a)):
            raise ValueError("Wrong provider, season or competition")
        starters = a[a.position != "Sub"].groupby(["fixture_id","side"]).size()
        keepers = a[a.position == "GK"].groupby(["fixture_id","side"]).size()
        if (len(keepers) != 760 or not keepers.eq(1).all() or len(starters) != 760 or not starters.eq(11).all() or set(a.fixture_id) != set(f.fixture_id)
                or a.duplicated(["fixture_id","player_id"]).any() or not a.side.isin(["h","a"]).all()
                or not np.isfinite(a[["xg","xa","minutes","player_id"]]).all().all()
                or not a.minutes.between(0,130).all() or (a[["xg","xa"]]<0).any().any()):
            raise ValueError("Invalid appearance archive")
    if (len(f) != 380 or f.fixture_id.nunique() != 380 or s.shot_id.nunique() != len(s)
            or not s.result.isin(["SavedShot","Goal","MissedShots","ShotOnPost","BlockedShot","OwnGoal"]).all()
            or set(s.fixture_id) != set(f.fixture_id) or not s.side.isin(["h","a"]).all()
            or not s.situation.isin(["OpenPlay","Penalty","FromCorner","DirectFreekick","SetPiece"]).all()
            or not ((s[["x","y","understat_xg"]] >= 0) & (s[["x","y","understat_xg"]] <= 1)).all().all()):
        raise ValueError(f"Invalid shot archive {year}")
    totals = s.result.isin(["Goal","OwnGoal"]).groupby(s.fixture_id).sum()
    if not f.fixture_id.map(totals).eq(f.score.str.split("-").apply(lambda x: sum(map(int,x)))).all():
        raise ValueError("Shot goals disagree with match totals")
    return f, s, a


def pressure():
    read_archive()  # verifies the pinned team archive
    teams = pd.read_csv(ARCHIVE).query("league == 'EPL'")
    return {(r.season, r.date, club(r.team), r.home_away): r for r in teams.itertuples()}


def observations(frame):
    tactics = pressure()
    output, counts = {}, {}
    for season, group in frame.groupby("Season"):
        year = int(season[:4])
        fixtures, shots, apps = season_data(year)
        counts[season] = dict(shots=len(shots), appearances=0 if apps is None else len(apps))
        events = shots[shots.result != "OwnGoal"].copy()
        xg = events.understat_xg
        events["npx"] = xg.where(events.situation != "Penalty", 0.)
        events["box"] = ((events.x >= .843) & events.y.between(.204, .796) & (events.situation != "Penalty")).astype(int)
        events["chance"] = (events.npx >= .30).astype(int)
        events["attempts"] = (events.situation != "Penalty").astype(int)
        for name, situation in (("corner","FromCorner"), ("free","DirectFreekick"), ("set","SetPiece")):
            events[name] = xg.where(events.situation == situation, 0.)
        events["cross"] = events.last_action.eq("Cross").astype(int)
        events["through"] = events.last_action.eq("Throughball").astype(int)
        events["save"] = events.result.eq("SavedShot").astype(int)
        events["concede"] = events.result.eq("Goal").astype(int)
        fields = ["npx","box","chance","attempts","corner","free","set","cross","through","save","concede"]
        sums = events.groupby(["fixture_id","side"])[fields].sum().to_dict("index")
        rosters = {}
        if apps is not None:
            for r in apps.itertuples():
                rosters.setdefault((r.fixture_id, r.side), []).append((r.player_id,r.position,r.minutes,r.xg+r.xa))
        index = {(club(r.home),club(r.away)): r for r in fixtures.itertuples()}
        for r in group.itertuples():
            match = index.pop((r.HomeTeam,r.AwayTeam))
            days = (pd.Timestamp(match.date) - pd.Timestamp(r.Date)).days
            if days not in ((0,1) if year < 2017 else (0,)) or match.score != f"{int(r.FTHG)}-{int(r.FTAG)}":
                raise ValueError(f"Conflicting event fixture {season} {r.HomeTeam} {r.AwayTeam} {days}")
            sides = []
            for side, team in (("h",r.HomeTeam),("a",r.AwayTeam)):
                key = match.fixture_id, side
                stats = sums.get(key, dict.fromkeys(fields, 0.)).copy()
                if key not in sums and (year < 2017 or getattr(match,"home_xg" if side=="h" else "away_xg") != 0):
                    raise ValueError("Unverified zero-shot team")
                if year < 2025:
                    t = tactics[season,match.date,team,side]
                    expected = (r.FTHG,r.FTAG) if side == "h" else (r.FTAG,r.FTHG)
                    if (t.goals_for,t.goals_against) != expected:
                        raise ValueError("Tactical record disagrees with result")
                    stats.update(ppda=t.ppda_att/max(1,t.ppda_def), deep=t.deep)
                stats["players"] = rosters.get(key, [])
                sides.append(stats)
            output[season,r.HomeTeam,r.AwayTeam] = sides
        if index:
            raise ValueError("Unmatched event fixtures")
    return output, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    sync(parser.parse_args().refresh)
    print(json.dumps(observations(history())[1], indent=2))
