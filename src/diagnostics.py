"""Fixture-level diagnostics. Probability arrays always use away, draw, home."""
import numpy as np
import pandas as pd

from scripts import goal_models as goals
from scripts.backtest_models import paired_loss

KEY = ["Season", "Date", "HomeTeam", "AwayTeam"]
OUTCOME = ["accuracy", "outcome_loss", "brier"]
SCORES = OUTCOME + ["exact", "top3", "score_loss", "joint_objective", "total_mae",
                    "home_bias", "away_bias", "total_bias", "draw_bias"]


def summarize(frame, columns=SCORES, weights=None):
    values = frame[columns].to_numpy(float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a non-empty set of finite measurements")
    return dict(n=len(frame), **dict(zip(columns, np.average(values, axis=0, weights=weights).tolist())))


def outcome_rows(frame, probabilities):
    p = np.asarray(probabilities, dtype=float)
    if (p.shape != (len(frame), 3) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Expected normalized away/draw/home probabilities")
    y = 1 + np.sign(frame.FTHG - frame.FTAG).to_numpy(dtype=int)
    pred = p.argmax(axis=1)
    rows = frame[KEY].reset_index(drop=True).copy()
    rows[list(goals.OUTCOMES)] = p
    return rows.assign(actual=y, pick=pred, confidence=p.max(axis=1),
                       accuracy=(pred == y).astype(float),
                       outcome_loss=-np.log(p[np.arange(len(y)), y].clip(1e-15)),
                       brier=np.square(p - np.eye(3)[y]).sum(axis=1),
                       draw_bias=p[:, 1] - (y == 1))


def score_rows(frame, grids, probabilities=None):
    grids = np.asarray(grids)
    if (grids.shape != (len(frame), *goals.RESULT.shape) or not np.isfinite(grids).all()
            or (grids < 0).any() or not np.allclose(grids.sum(axis=(1, 2)), 1)):
        raise ValueError("Invalid scoreline distribution")
    if probabilities is None:
        probabilities = [goals.outcome_probs(g) for g in grids]
    rows = outcome_rows(frame, probabilities)
    home, away = frame.FTHG.to_numpy(int), frame.FTAG.to_numpy(int)
    records = [goals.metrics(grid, h, a) for grid, h, a in zip(grids, home, away, strict=True)]
    for col in ("exact", "top3", "score_loss", "total_mae"):
        rows[col] = [r[col] for r in records]
    rows["joint_objective"] = (rows.outcome_loss + rows.score_loss) / 2
    rows["home_bias"] = (grids * goals.HOME).sum(axis=(1, 2)) - home
    rows["away_bias"] = (grids * goals.AWAY).sum(axis=(1, 2)) - away
    rows["total_bias"] = rows.home_bias + rows.away_bias
    h, a = np.unravel_index(grids.reshape(len(rows), -1).argmax(axis=1), goals.RESULT.shape)
    rows["modal_total_error"] = h + a - home - away
    rows["actual_goals"] = home + away
    rows["expected_goals"] = rows.actual_goals + rows.total_bias
    for total in range(6):
        rows[f"goals_{total}"] = grids[:, (goals.HOME + goals.AWAY) == total].sum(axis=1)
    rows["goals_6"] = grids[:, (goals.HOME + goals.AWAY) >= 6].sum(axis=1)
    return rows


def compare(models, reference, metrics=("outcome_loss", "score_loss", "joint_objective")):
    """Candidate minus reference on shared fixtures only, with paired week intervals."""
    rows = pd.concat([frame.assign(model=name) for name, frame in models.items()], ignore_index=True)
    return {metric: paired_loss(rows.assign(match_log_loss=rows[metric]), reference) for metric in metrics}


def calibration(rows):
    result = {}
    for index, name in enumerate((*goals.OUTCOMES, "confidence")):
        p = rows[name]
        y = rows.accuracy if name == "confidence" else (rows.actual == index).astype(float)
        bands = pd.DataFrame({"mean_probability": p, "observed": y})
        bands = bands.groupby(np.minimum((p * 10).astype(int), 9))
        result[name] = dict(mean_probability=float(p.mean()), observed=float(y.mean()),
                            bins={f"{k*10}-{(k+1)*10}%": summarize(g, ["mean_probability", "observed"])
                                  for k, g in bands})
        if name != "confidence":
            result[name].update(picks=int((rows.pick == index).sum()), actual=int(y.sum()),
                                hits=int(((rows.pick == index) & (y == 1)).sum()))
    return result


def previous_clubs(history):
    return {season: set(g.HomeTeam) | set(g.AwayTeam) for season, g in history.groupby("Season")}


def segments(rows, features, clubs):
    """Use only pre-match information to form groups. Teams appear once per appearance."""
    f = features.reset_index(drop=True)
    if not rows[KEY].equals(f[KEY]):
        raise ValueError("Misaligned diagnostic features")
    promoted = []
    for r in f.itertuples():
        year = int(r.Season[:4])
        prior = clubs[f"{year-1}/{year % 100:02}"]
        promoted.append("promoted involved" if {r.HomeTeam, r.AwayTeam} - prior else "returning clubs")
    # Count earlier appearances in the full schedule, including unscored games.
    groups = {
        "elo_gap": pd.cut(f.Elo_Diff.abs(), [-1, 50, 150, np.inf], labels=["0-50", "51-150", "over 150"]),
        "favourite": np.select([rows.home >= .5, rows.away >= .5], ["home", "away"], "neither above 50%"),
        "season_stage": pd.cut(f.appearance, [0, 10, 28, np.inf], labels=["first 10", "11-28", "29+"]),
        "promotion": promoted,
        "congestion": np.where((f.Home_Congestion_Flag + f.Away_Congestion_Flag) > 0,
                               "at least one congested", "neither congested"),
    }
    if "lead_hours" in f:
        groups["lead_time"] = pd.cut(f.lead_hours, [0, 24, 72, np.inf], labels=["up to 24h", "24-72h", "over 72h"])
    out = {name: {str(k): summarize(g) for k, g in rows.groupby(list(keys), observed=True)}
           for name, keys in groups.items()}
    out["club"] = {}
    for club in sorted(set(rows.HomeTeam) | set(rows.AwayTeam)):
        home = rows.HomeTeam == club
        involved = home | (rows.AwayTeam == club)
        sub = rows[involved]
        own_bias = rows.home_bias.where(home, rows.away_bias)[involved]
        win_bias = rows.home.where(home, rows.away) - (rows.actual == np.where(home, 2, 0))
        out["club"][club] = dict(**summarize(sub), goals_for_bias=float(own_bias.mean()),
                                 win_probability_bias=float(win_bias[involved].mean()))
    return out


def diagnostics(rows, features, clubs):
    # Estimate signed forecast error vs zero using the same paired calendar-week bootstrap.
    biases = ["draw_bias", "total_bias", "home_bias", "away_bias"]
    zero = rows.assign(**dict.fromkeys(biases, 0.0))
    intervals = compare({"estimate": rows, "zero": zero}, "zero", biases)
    weeks = pd.to_datetime(rows.Date).dt.to_period("W").nunique()
    return dict(summary=summarize(rows), calendar_weeks=weeks,
                bias_intervals={k: v["estimate"]["interval_95"] for k, v in intervals.items()},
                calibration=calibration(rows), segments=segments(rows, features, clubs),
                actual_goals=float(rows.actual_goals.mean()), expected_goals=float(rows.expected_goals.mean()),
                total_goal_distribution={
                    str(n) if n < 6 else "6+": dict(expected=float(rows[f"goals_{n}"].mean()),
                                                    observed=float((rows.actual_goals.clip(upper=6) == n).mean()))
                    for n in range(7)},
                modal_total_error={str(k): int(n) for k, n in rows.modal_total_error.value_counts().sort_index().items()})


def market_benchmark(frame, models, quotes):
    """quotes contains one away/draw/home vector or None per match, never a training input."""
    if len(quotes) != len(frame):
        raise ValueError("Misaligned quotes")
    valid = np.array([p is not None for p in quotes], dtype=bool)
    if not valid.any():
        return {"n": 0}
    market = outcome_rows(frame[valid], [p for p in quotes if p is not None])
    matched = {"market": market}
    for name, model in models.items():
        if not model[KEY].reset_index(drop=True).equals(frame[KEY].reset_index(drop=True)):
            raise ValueError("Misaligned market comparison")
        matched[name] = model.loc[valid]
    return dict(n=len(market), scores={k: summarize(v, OUTCOME) for k, v in matched.items()},
                paired=compare(matched, "market", ["outcome_loss"]))
