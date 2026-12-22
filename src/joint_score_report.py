"""Render historical performance and calibration of the joint scoring trials."""

NAMES = {"production": "Approved forecast", "form": "Form", "season": "Season adjustment",
         "groups": "Historical groups", "context": "Historical groups with slope",
         "shared": "Shared update", "separate": "Update by result", "carry": "Previous season carried over",
         "mixed": "Equal mixture"}

EVENTS = {"both_score": "Both teams score", "home_clean": "Home clean sheet",
          "away_clean": "Away clean sheet", "both_two": "Both teams score at least two",
          "high_draw": "Draw of 2–2 or higher", "0-0": "0–0", "1-0": "1–0", "0-1": "0–1",
          "1-1": "1–1", "2-2": "2–2"}


def performance(scores):
    lines = ["| Model | Exact picks | Exact rate | Top 3 | Score log loss | Score Brier |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, m in scores.items():
        lines.append(f"| {NAMES[key]} | {round(m['exact'] * m['n'])} | {m['exact']:.2%} | "
                     f"{m['top3']:.2%} | {m['score_loss']:.5f} | {m['score_brier']:.5f} |")
    return "\n".join(lines)


def interval(result, scale=1):
    low, high = result["interval_95"]
    return f"{scale * result['delta']:+.5f} ({low * scale:+.5f} to {high * scale:+.5f})"


def render(report):
    result = report["evaluation"]
    scores, paired = result["scores"], result["paired_vs_season"]
    production = report["production"]
    dev = report["development"]["scores"]
    base, mix = scores["season"], scores["mixed"]
    n = base["n"]
    lines = [
        "# Joint scoreline trials",
        f"Across {n:,} fixtures, the equal mixture changed correct first picks by "
        f"{round((mix['exact'] - base['exact']) * n):+d} and correct top-three lists by "
        f"{round((mix['top3'] - base['top3']) * n):+d} versus the season adjustment. "
        "The score log loss interval includes zero. Keep the model in prospective trials.",
        "## Historical forecasts with form outcome probabilities",
        performance(scores),
        "All methods keep each fixture’s home, draw and away probabilities fixed. Lower log loss and "
        "Brier scores indicate better probability forecasts. First picks and top-three lists measure ranking.",
        "## Calibration by event",
        "Expected counts sum each event’s forecast probability across matches. A 0–0 gives both teams "
        "a clean sheet. The event rows overlap.",
        "| Event | Observed | Season expected | Update by result | Carry over | Equal mixture |\n"
        "|---|---:|---:|---:|---:|---:|",
    ]
    for event, label in EVENTS.items():
        values = [scores[k]["events"][event]["expected"] for k in ("season", "separate", "carry", "mixed")]
        lines[-1] += (f"\n| {label} | {base['events'][event]['actual']} | "
                      + " | ".join(f"{v:.1f}" for v in values) + " |")
    lines += [
        "## Equal mixture minus season adjustment",
        "The paired 95% intervals use 2,000 resamples of calendar weeks within each season. "
        "Positive changes favour the mixture for hit rates. Negative changes favour it for losses.",
        "| Measure | Change (95% interval) |\n|---|---:|",
    ]
    measures = {"exact": "Exact rate in percentage points", "top3": "Top 3 in percentage points",
                "score_loss": "Score log loss", "score_brier": "Score Brier",
                **{k: EVENTS[k] + " Brier" for k in ("both_score", "home_clean", "away_clean", "high_draw")}}
    for key, label in measures.items():
        value = interval(paired[key]["mixed"], 100 if key in ("exact", "top3") else 1)
        lines[-1] += f"\n| {label} | {value} |"
    lines += [
        "## Season breakdown",
        "| Season | Season exact | Mixture exact | Season log loss | Mixture log loss |\n|---|---:|---:|---:|---:|",
    ]
    for name, fold in report["seasons"].items():
        a, b = fold["scores"]["season"], fold["scores"]["mixed"]
        lines[-1] += (f"\n| {name} | {a['exact']:.2%} | {b['exact']:.2%} | "
                      f"{a['score_loss']:.5f} | {b['score_loss']:.5f} |")
    lines += [
        f"## Approved outcome probabilities on {production['season']}",
        f"The approved forecast uses its existing neural score grid. The alternatives use the approved "
        f"blend’s outcome probabilities on the same {production['scores']['production']['n']} matches. "
        "Compare with the season adjustment here to isolate the joint calibration effect.",
        performance(production["scores"]),
        "## How to interpret the trial",
        "The study uses league history from 2015/16. Each season’s form model trains on earlier seasons. "
        "Historical cutoffs precede kickoff by 24 hours and results have a three-hour delay. "
        "A score falls into one of nine groups given by the result and the lower team's goals "
        "(zero, one or at least two). Adjustments preserve the relative probabilities of scores in a group.",
        f"Historical groups fit regularised corrections to the season adjustment from earlier seasons’ forecasts. "
        f"The slope variant also adjusts how strongly the model responds to the initial odds. On 2020/21 "
        f"through 2022/23, {NAMES[report['selected']]} had the lower loss of the two "
        f"({dev[report['selected']]['score_loss']:.5f}). The existing season adjustment scored "
        f"{dev['season']['score_loss']:.5f}.",
        f"The adaptive methods update form using current-season counts and the equivalent of {report['prior']} "
        "historical matches per distribution. Shared update pools results. Update by result estimates separate "
        "frequencies for wins, draws and losses. Carry over starts with the previous season’s counts and fades "
        "them linearly as matches are played. The equal mixture averages the complete carry-over and season "
        "adjustment grids.",
        "These seasons were previously inspected. The adaptive methods and mixture were added after inspecting "
        "earlier comparisons. Intervals do not account for this selection. Confirm performance on new fixtures "
        "before considering any production change.",
        f"Approved version `{report['approved']}`. [Complete results and paired intervals](joint_scores.json)",
    ]
    return "\n\n".join(lines) + "\n"
