"""Season-local features derived from events available before a match cutoff."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

WINDOWS = (3, 5, 10, 20)
GROUPS = {
    "shot_quality": [f"{key}_{w}" for w in WINDOWS for key in
                     ("npx_attack", "npx_defence", "npx_total", "quality", "box", "chance")],
    "set_pieces": [f"{k}_{side}" for k in ("corner", "free", "set") for side in ("attack", "defence")],
    "style": ["cross_match", "through_match"],
    "pressure": ["ppda_gap", "deep_match", "press_match"],
    "keeper": ["save_gap", "keeper_change"],
    "players": ["creation_gap", "replacement_gap", "continuity_gap"],
}


def player_estimates(history):
    """Project selection from prior starts and minutes, with position-specific replacements."""
    stats = defaultdict(lambda: defaultdict(float))
    for age, (own, opp) in enumerate(reversed(history)):
        for pid, pos, minutes, created in own["players"]:
            player = stats[pid]
            player["priority"] += .7**age * (.6 * (pos != "Sub") + .4 * minutes / 90)
            player["created"] += created
            player["minutes"] += minutes
            if pos != "Sub" and "role" not in player:
                player["role"] = "GK" if pos == "GK" else ("D" if pos in ("DC","DR","DL") else
                                                          "F" if pos.startswith("FW") else "M")
            if pos == "GK" and minutes == 90:
                player["saves"] += opp["save"]
                player["faced"] += opp["save"] + opp["concede"]
    if not history or not stats:
        return np.zeros(5)
    previous = {p for p, pos, _, _ in history[-1][0]["players"] if pos != "Sub"}
    ordered = sorted((p for p in stats if "role" in stats[p]), key=lambda p: (-stats[p]["priority"], p))
    keeper = next(p for p in ordered if stats[p]["role"] == "GK")
    candidates = [p for p in ordered if stats[p]["role"] != "GK"]
    xi = candidates[:10]

    def contribution(pid):
        p = stats[pid]
        prior = {"D": .1, "M": .25, "F": .5}[p["role"]]
        return (p["created"] - prior * p["minutes"] / 90) / (6 + p["minutes"] / 90)

    value = sum(map(contribution, xi))
    gaps = []
    for pid in xi:
        sub = next((q for q in candidates[10:] if stats[q]["role"] == stats[pid]["role"]), None)
        gaps.append(contribution(pid) - (contribution(sub) if sub is not None else 0.))
    gk = stats[keeper]
    return np.array([(gk["saves"] - .7 * gk["faced"]) / (gk["faced"] + 30),
                     float(keeper not in previous), value, np.mean(gaps), len(previous.intersection(xi))/10])


def side_features(history):
    own = [x for x, _ in history]
    opp = [x for _, x in history]

    def avg(items, key, n=10, prior=0.):
        records = items[-n:]
        return (sum(r[key] for r in records) + 5*prior) / (len(records) + 5)

    result = {}
    for n in WINDOWS:
        attack = avg(own, "npx", n, 1.3)
        defence = avg(opp, "npx", n, 1.3)
        result.update({f"npx_attack_{n}": attack, f"npx_defence_{n}": defence,
                       f"npx_total_{n}": attack + defence,
                       f"quality_{n}": attack / avg(own, "attempts", n, 12),
                       f"box_{n}": avg(own, "box", n, 7), f"chance_{n}": avg(own, "chance", n, 1)})
    for k in ("corner", "free", "set", "cross", "through"):
        result[k + "_attack"] = avg(own, k)
        result[k + "_defence"] = avg(opp, k)
    if not own or "ppda" in own[0]:
        result.update(ppda=avg(own,"ppda", prior=12), deep=avg(own,"deep", prior=6),
                      allowed=avg(opp,"deep", prior=6))
    return result


def features(home, away, year):
    h, a = side_features(home), side_features(away)
    out = {k: h[k]-a[k] for group in ("shot_quality", "set_pieces") for k in GROUPS[group]}
    for n in WINDOWS:
        k = f"npx_total_{n}"
        out[k] = (h[k] + a[k]) / 2
    for k in ("cross", "through"):
        out[k+"_match"] = h[k+"_attack"] * a[k+"_defence"] - a[k+"_attack"] * h[k+"_defence"]
    if year < 2025:
        out.update(ppda_gap=h["ppda"] - a["ppda"],
                   deep_match=h["deep"] * a["allowed"] - a["deep"] * h["allowed"],
                   press_match=h["deep"]/a["ppda"] - a["deep"]/h["ppda"])
    if year >= 2017:
        gap = player_estimates(home) - player_estimates(away)
        out.update(zip(GROUPS["keeper"] + GROUPS["players"], gap))
    return out


def enrich(frame, observations, delay=24):
    if delay < 3 or not frame.Season.is_monotonic_increasing:
        raise ValueError("Invalid publication delay or season order")
    output = []
    for season, group in frame.groupby("Season", sort=False):
        histories = defaultdict(lambda: deque(maxlen=20))
        rows = list(group.itertuples())
        available = pd.to_datetime(group.result_available_utc, utc=True) + pd.Timedelta(hours=delay-3)
        cutoffs = pd.to_datetime(group.cutoff_utc, utc=True)
        if not cutoffs.is_monotonic_increasing:
            raise ValueError("Nonchronological forecast cutoffs")
        pos = 0
        for row, cutoff in zip(rows, cutoffs, strict=True):
            while pos < len(rows) and available.iloc[pos] <= cutoff and rows[pos].Date < row.Date:
                prev = rows[pos]
                h, a = observations[season,prev.HomeTeam,prev.AwayTeam]
                histories[prev.HomeTeam].append((h,a))
                histories[prev.AwayTeam].append((a,h))
                pos += 1
            output.append(features(histories[row.HomeTeam], histories[row.AwayTeam], int(season[:4])))
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(output)], axis=1)
