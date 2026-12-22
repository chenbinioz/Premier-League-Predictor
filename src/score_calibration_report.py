"""Render the scoreline calibration backtest from its machine-readable results."""
from src.diagnostic_report import interval

NAMES = {"form": "Form", "season": "Season scoring rate", "tail": "Four-plus goals",
         "temperature": "Temperature", "cells": "Individual scores",
         "production": "Production", "reconciled": "Neural scores rescaled to the blend"}


def comparison(scores):
    lines = ["| Method | Score log loss | Score Brier | Goal bias | First pick probability | Exact | Top 3 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in scores.items():
        lines.append(f"| {NAMES[name]} | {row['score_loss']:.5f} | {row['score_brier']:.5f} | "
                     f"{row['total_bias']:+.3f} | {row['first_probability']:.2%} | "
                     f"{row['exact']:.2%} | {row['top3']:.2%} |")
    return "\n".join(lines)


def events(scores):
    lines = ["| Event | Observed | Form expected | Season expected | Four-plus method expected |",
             "|---|---:|---:|---:|---:|"]
    for name in ("0-0", "1-0", "0-1", "1-1", "2-1", "1-2", "2-2", "4+", "5+"):
        actual = scores["form"]["events"][name]["actual"]
        estimates = [scores[k]["events"][name]["expected"] for k in ("form", "season", "tail")]
        lines.append(f"| {name} | {actual} | " + " | ".join(f"{n:.1f}" for n in estimates) + " |")
    return "\n".join(lines)


def render(report):
    scores = report["evaluation"]["scores"]
    pairs = report["evaluation"]["paired"]
    prod = report["production"]
    draw = scores["form"]["events"]["1-1"]
    sections = [
        "# Scoreline calibration",
        f"The study covers {scores['form']['n']:,} fixtures across {', '.join(report['seasons'])}. "
        "Each adjustment redistributes probability among scores within home wins, draws and away wins. "
        "The probabilities of the three outcomes stay fixed.",
        comparison(scores),
        "Lower log loss and Brier scores are better. Goal bias is forecast minus observed goals per match. "
        "First pick probability averages the probability assigned to each leading score. Exact measures how "
        "often it occurred. Agreement of these averages can hide errors within probability bands.",
        "## Changes from form",
        f"The season adjustment changed score log loss by {interval(pairs['score_loss']['season'])} "
        f"and score Brier by {interval(pairs['score_brier']['season'])}. "
        f"The exploratory four-plus adjustment changed score log loss by {interval(pairs['score_loss']['tail'])}.",
        "| Season | Form loss | Season adjustment minus form | Four-plus minus form | Observed 4+ | "
        "Form expected 4+ | Season expected 4+ |\n|---|---:|---:|---:|---:|---:|---:|",
    ]
    for season, fold in report["seasons"].items():
        base = fold["scores"]["form"]
        loss = fold["paired"]["score_loss"]
        high = base["events"]["4+"]
        sections[-1] += (f"\n| {season} | {base['score_loss']:.5f} | {loss['season']['delta']:+.5f} | "
                         f"{loss['tail']['delta']:+.5f} | {high['actual']} | {high['expected']:.1f} | "
                         f"{fold['scores']['season']['events']['4+']['expected']:.1f} |")
    sections += [
        "## Which scores were misestimated?",
        f"Form ranked 1–1 first {draw['first_picks']} times. Adding its 1–1 probabilities gives "
        f"{draw['expected']:.1f} expected draws of that score, compared with {draw['actual']} observed. "
        "A frequent first pick alone gives no reason to suppress that score.",
        events(scores),
        "Expected counts sum the probabilities across fixtures. The 4+ and 5+ rows count total goals "
        "and overlap the individual scores.",
        "### Reliability of the season adjustment for four or more goals",
        "| Forecast band | Matches | Mean forecast | Observed |\n|---|---:|---:|---:|",
    ]
    for band in scores["season"]["high_bands"]:
        sections[-1] += (f"\n| {band['low']:.0%}–{band['high']:.0%} | {band['n']} | "
                         f"{band['forecast']:.2%} | {band['actual']:.2%} |")
    sections += [
        f"## Production comparison on {prod['season']}",
        f"Only these {prod['scores']['production']['n']} matches use the approved model "
        f"`{report['approved']}`. Production uses neural scores and blended outcome probabilities. "
        "Every alternative below keeps the approved blended outcomes. The form row uses form probabilities "
        "within each result. Compare season and four-plus with this row to isolate the extra adjustment.",
        comparison(prod["scores"]),
        f"Form with fixed production outcomes changed score loss by "
        f"{interval(prod['paired']['score_loss']['form'])} versus production.",
        "## Method and limitations",
        "Form trains on completed earlier seasons starting in 2015/16. The historical forecast cutoff "
        "is 24 hours before kickoff with a three-hour result delay. At each cutoff, current-season goals "
        f"are averaged with {report['prior']} matches at the historical league mean. Each score gets a "
        "multiplier equal to the change in scoring rate raised to its goal total. The four-plus variant "
        "uses the change in odds of at least four goals and adjusts only that group before normalisation.",
        "Temperature rescales the concentration of the grid. Individual score ratios use 100 pseudo-counts "
        "and cover totals up to five goals. Both use only earlier seasons’ out-of-season predictions.",
        "These seasons have been examined in earlier experiments. The four-plus variant was added after "
        "reviewing the season adjustment. Intervals resample paired calendar weeks within seasons 2,000 times. "
        "They do not account for model selection or future shifts between seasons. Keep both adjustments "
        "in prospective trials pending new results.",
        "[Full metrics, probability bands and paired intervals](score_calibration.json)",
    ]
    return "\n\n".join(sections) + "\n"
