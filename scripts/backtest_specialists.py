"""Season-forward evaluations of form, draw, total goals and projected lineups."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from scripts import form_specialists as models, goal_models as goals
from scripts.advanced_goals import negative_binomial
from scripts.backtest_models import replay
from scripts.backtest_players import training_players, export_rates
from scripts.shadow_forecasts import HISTORY
from src.data.state_manager import SEASON
from src.diagnostics import SCORES, compare, score_rows, summarize

METRICS = SCORES + ["draw_brier", "total_loss"]


def evaluate(test, predictions):
    result = {}
    actual = (test.FTHG + test.FTAG).to_numpy(int)
    for name, grid in predictions.items():
        rows = score_rows(test, grid)
        rows["draw_brier"] = np.square(rows.draw_bias)
        mass = (grid * ((goals.HOME + goals.AWAY) == actual[:, None, None])).sum(axis=(1, 2))
        rows["total_loss"] = -np.log(mass)
        rows["close"] = test.Elo_Diff.abs().to_numpy() <= 50
        rows["model"] = name
        result[name] = rows
    return pd.concat(result.values(), ignore_index=True)


def summarize_group(rows):
    groups = {k: g for k, g in rows.groupby("model")}
    metrics = ["joint_objective", "outcome_loss", "score_loss", "draw_brier", "total_loss"]
    result = dict(scores={k: summarize(g, METRICS) for k, g in groups.items()},
                  paired_vs_form=compare(groups, "form", metrics))
    if "blend" in groups:
        result["player_increment"] = compare({k: groups[k] for k in ("control", "blend")}, "control", metrics)
    return result


def report(rows):
    return dict(all=summarize_group(rows), close=summarize_group(rows[rows.close]),
                seasons={s: {k: summarize(g, METRICS) for k, g in group.groupby("model")}
                         for s, group in rows.groupby("Season")})


def backtest(frame, players):
    team, player = [], []
    for season in sorted(frame.Season.unique())[1:]:
        train, test = frame[frame.Season < season], frame[frame.Season == season]
        first = pd.to_datetime(test.cutoff_utc, utc=True).min()
        if not (pd.to_datetime(train.result_available_utc, utc=True) < first).all():
            raise ValueError("Training overlaps test cutoffs")
        params = models.fit(train)
        team.append(evaluate(test, models.predict(params, test)))
        prior, subset = players[players.Season < season], players[players.Season == season]
        if prior.empty or subset.empty:
            continue
        form = models.predict(params, subset)["form"]
        squad = negative_binomial(models.rates(subset, export_rates(prior)), 0)
        # A second mixture with the same short training window but no player inputs.
        short = negative_binomial(models.rates(subset, export_rates(prior, goals.COLUMNS)), 0)
        player.append(evaluate(subset, dict(form=form, squad=squad, blend=models.with_squad(form, squad),
                                            control=models.with_squad(form, short))))
    return pd.concat(team, ignore_index=True), pd.concat(player, ignore_index=True)


def run():
    raw = pd.concat([pd.read_csv(p) for p in HISTORY], ignore_index=True)
    frame = replay(raw[raw.Season < SEASON], 24, 3)
    if not frame.groupby("Season").size().eq(380).all():
        raise ValueError("Incomplete historical season")
    players, skipped = training_players(frame)
    team, player = backtest(frame, players)
    return dict(version=models.VERSION, horizon_hours=24, training_only=frame.Season.min(),
                skipped_lineups=skipped, team=report(team), projected=report(player))


def render(results):
    from src.diagnostic_report import interval, table

    team, players = results["team"], results["projected"]
    all_matches, close = team["all"], team["close"]
    lineups = players["all"]
    change = lineups["paired_vs_form"]["joint_objective"]["blend"]
    control = lineups["player_increment"]["joint_objective"]["blend"]
    sections = [
        "# Form model trials",
        "Each season uses earlier seasons for training. Outcome and scoreline log loss carry equal weight. "
        "Lower losses are better. All forecasts are independent of bookmaker odds.",
        "## Team forecasts",
        table(all_matches["scores"]),
        "Form uses Elo, a shot-quality proxy and opponent-adjusted attack and defence differences. "
        "Levels adds both clubs’ combined attack and defence ratings. Totals models the total goal rate "
        "and retains the form scoring shares. Draws adjusts the diagonal of the score grid using fitted draw odds.",
        "## Matches within 50 Elo points",
        table(close["scores"]),
        "Negative goal error means too few goals were forecast. The Brier score measures draw probability error. "
        "Total loss scores the probability assigned to the observed goal total.",
        "| Forecast | Mean goal error | Draw Brier | Total loss | Change in joint loss vs form |\n"
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in close["scores"].items():
        delta = close["paired_vs_form"]["joint_objective"].get(name)
        sections[-1] += (f"\n| {name} | {stats['total_bias']:+.4f} | {stats['draw_brier']:.5f} | "
                         f"{stats['total_loss']:.5f} | {interval(delta) if delta else 'Reference'} |")
    sections += [
        "## Projected lineups",
        table(lineups["scores"]),
        "The squad model uses prior player appearances and projected starters. Blend averages its score grid "
        "with the full-history form grid. Control replaces the squad model with form fitted on the same "
        "shorter player archive. Only fixtures covered by both sources enter this comparison.",
        f"Blend minus form in joint loss was {interval(change)}. "
        f"Blend minus control was {interval(control)}.",
        "Historical projections exclude current-fixture starter flags. Availability reports and confirmed XIs "
        "are evaluated prospectively in separate stages. Each stage has its own form forecast for comparison.",
        "## Review",
        "Intervals resample calendar weeks within seasons 2,000 times. These are exploratory comparisons across "
        "multiple models. An interval crossing zero leaves the direction of the change uncertain. "
        "All production changes require manual review.",
    ]
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    results = run()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "specialist_summary.md").write_text(render(results))
    (args.output_dir / "specialist_summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
