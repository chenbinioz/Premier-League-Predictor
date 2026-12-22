"""Season-local pre-match team strength from observed provider xG."""
from collections import defaultdict, deque
from math import isfinite

BASE = ["xg_attack", "xg_defence", "xg_total"]
ADJUSTED = ["xg_adjusted_attack", "xg_adjusted_defence"]
EXTRAS = ["finishing", "quality"]
NON_PENALTY = ["npxg_attack", "npxg_defence"]


class ExpectedGoals:
    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=10))

    def average(self, team, field, prior=0.0):
        total, weight = 5 * prior, 5
        for age, record in enumerate(reversed(self.history[team])):
            value = record.get(field)
            if value is not None:
                w = 0.5 ** (age / 5)
                total += w * value
                weight += w
        return total / weight

    def observe(self, home, away, xg, goals, shots=(None, None), npxg=(None, None)):
        if len(xg) != 2 or any(v is None or not isfinite(v) or v < 0 for v in xg):
            raise ValueError("Invalid match xG")
        if any(v is not None and (not isfinite(v) or not 0 <= v <= xg[i] + 1e-6)
               for i, v in enumerate(npxg)):
            raise ValueError("Non-penalty xG outside match xG")
        teams = (home, away)
        records = []
        for i, opponent in enumerate((away, home)):
            records.append(dict(
                attack=xg[i], defence=xg[1-i],
                adjusted_attack=xg[i] - self.average(opponent, "defence", 1.4),
                adjusted_defence=xg[1-i] - self.average(opponent, "attack", 1.4),
                finishing=goals[i] - xg[i],
                quality=xg[i] / shots[i] if shots[i] and shots[i] > 0 else None,
                np_attack=npxg[i], np_defence=npxg[1-i]))
        # Both opponents' expectations must precede the result.
        for team, record in zip(teams, records):
            self.history[team].append(record)

    def features(self, home, away):
        def difference(field, prior=0.0):
            return self.average(home, field, prior) - self.average(away, field, prior)

        return dict(xg_attack=difference("attack", 1.4), xg_defence=difference("defence", 1.4),
                    xg_total=sum(self.average(team, "attack", 1.4) for team in (home, away)),
                    xg_adjusted_attack=difference("adjusted_attack"),
                    xg_adjusted_defence=difference("adjusted_defence"),
                    finishing=difference("finishing"), quality=difference("quality", .1),
                    npxg_attack=difference("np_attack", 1.3), npxg_defence=difference("np_defence", 1.3))
