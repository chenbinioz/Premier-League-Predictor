"""Projected XIs from prior appearances, with position-specific shrinkage."""
from collections import Counter, defaultdict
from datetime import timedelta
from math import comb

POSITIONS = ("GK", "DEF", "MID", "FWD")
FEATURES = ["attack", "defence", "keeper", "depth", "continuity", "chemistry", "load7", "load28"]
COLUMNS = ["players_" + key for key in FEATURES]
# Approximate contributions per 90 minutes used as priors for sparse histories.
PRIOR = {"GK": .01, "DEF": .12, "MID": .32, "FWD": .50}
FORMATIONS = [(1, d, 10-d-f, f) for d in range(3, 6) for f in range(1, 4) if 2 <= 10-d-f <= 5]


class Squad:
    def __init__(self):
        self.history = []

    def observe(self, kickoff, players):
        if self.history and kickoff <= self.history[-1][0]:
            raise ValueError("Player observations must be chronological")
        if len({p["id"] for p in players}) != len(players):
            raise ValueError("Duplicate player in fixture")
        self.history.append((kickoff, players))

    def ratings(self, kickoff):
        totals = defaultdict(Counter)
        position = {}
        for age, (when, players) in enumerate(reversed(self.history)):
            if when >= kickoff:
                raise ValueError("Player information from target or future match")
            for p in players:
                key = p["id"]
                position.setdefault(key, p["pos"])
                t = totals[key]
                mins = p["minutes"]
                t["selection"] += .72 ** age * (.6 * p["starts"] + .4 * mins / 90)
                for days in (7, 28):
                    if kickoff - when <= timedelta(days=days):
                        t[f"load{days}"] += mins
                for stat in ("minutes", "goals_scored", "assists", "expected_goals",
                             "expected_assists", "expected_goals_conceded", "goals_conceded", "saves"):
                    t[stat] += p[stat]
        ratings = {}
        for key, t in totals.items():
            pos = position[key]
            n = t["minutes"] / 90
            attack = (.7 * (t["expected_goals"] + t["expected_assists"]) +
                      .3 * (t["goals_scored"] + t["assists"]) - PRIOR[pos] * n) / (n + 6)
            defence = (1.4 * n - t["expected_goals_conceded"]) / (n + 8)
            keeper = (t["expected_goals_conceded"] - t["goals_conceded"] +
                      .05 * (t["saves"] - 3 * n)) / (n + 10) if pos == "GK" else 0.
            defence *= {"GK": .15, "DEF": .35, "MID": .12, "FWD": .05}[pos]
            ratings[key] = dict(pos=pos, selection=t["selection"], attack=attack, defence=defence,
                                keeper=keeper, strength=attack + defence + keeper,
                                load7=t["load7"], load28=t["load28"])
        return ratings

    def lineup(self, kickoff, availability=None, confirmed=None):
        ratings = self.ratings(kickoff)
        availability = availability or {}
        pool = {k: r for k, r in ratings.items() if availability.get(k, 1) > 0}

        def priority(k):
            return pool[k]["selection"] * availability.get(k, 1)

        if confirmed is None:
            ordered = {pos: sorted((k for k in pool if pool[k]["pos"] == pos),
                                   key=lambda k: (-priority(k), k)) for pos in POSITIONS}
            choices = [[k for pos, count in zip(POSITIONS, shape) for k in ordered[pos][:count]]
                       for shape in FORMATIONS]
            xi = max((team for team in choices if len(team) == 11),
                     key=lambda team: sum(map(priority, team)), default=[])
        else:
            xi = list(confirmed)
            if len(set(xi)) != 11 or len(xi) != 11 or not set(xi) <= ratings.keys():
                raise ValueError("Expected eleven distinct known starters")
        if not xi:
            return None
        features = {field: sum(ratings[k][field] for k in xi)
                    for field in ("attack", "defence", "keeper", "load7", "load28")}
        bench = set(pool) - set(xi)
        replacements = {}
        for k in xi:
            same = [b for b in bench if ratings[b]["pos"] == ratings[k]["pos"]]
            replacements[k] = max(same, key=priority, default=None)
        features["depth"] = sum(ratings[b]["strength"] for b in replacements.values() if b is not None) / 11
        starts = [{p["id"] for p in team if p["starts"]} for _, team in self.history[-6:]]
        features["continuity"] = len(set(xi) & starts[-1]) / 11
        features["chemistry"] = sum(comb(len(set(xi) & s), 2) for s in starts) / (55 * len(starts))
        return dict(xi=xi, features=features, replacements=replacements)


def differences(home, away):
    return {f"players_{k}": home["features"][k] - away["features"][k] for k in FEATURES}
