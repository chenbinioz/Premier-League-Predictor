"""Render a compact review from the same numbers used for machine-readable diagnostics."""


def table(models):
    lines = ["| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in models.items():
        lines.append(f"| {name} | {m['n']} | {m['accuracy']:.2%} | {m['exact']:.2%} | {m['top3']:.2%} | "
                     f"{m['outcome_loss']:.4f} | {m['score_loss']:.4f} | {m['joint_objective']:.4f} |")
    return "\n".join(lines)


def interval(result):
    low, high = result["interval_95"]
    return f"{result['delta']:+.4f} (95% interval {low:+.4f} to {high:+.4f})"


def render(report):
    h, live = report["historical"], report["live"]
    test = h["production_holdout"]
    season = test["season"]
    fold = h["seasons"][season]
    base = test["base_window_form"]
    paired = test["paired_vs_production"]
    parts = ["# Prediction diagnostics",
             f"Approved version `{report['approved_version']}`. Promotion requires manual approval. "
             "Joint loss gives equal weight to outcome and exact-score log loss. Lower losses are better. "
             "The outcome also contributes to score probability, so review both components.",
             f"## Production comparison on {season}",
             table({"Production": test["summary"], "Form, same base dates": base,
                    "Form, expanding window": fold["form"], "Elo": fold["elo"]}),
             f"The fixed comparison trains the form model on {base['training']} matches from "
             f"{base['start']} to {base['end']}. Production also used later calibration and blend seasons. "
             "Both forecasts use a historical 24-hour replay. The season has already been inspected.",
             "Form with the same base dates minus production on paired matches",
             "\n".join(f"- {label} loss {interval(paired[key]['base_window_form'])}"
                       for key, label in (("outcome_loss", "Outcome"), ("score_loss", "Score"),
                                          ("joint_objective", "Joint")))]
    if "summary" in live:
        n = live["summary"]["n"]
        draw = live["calibration"]["draw"]
        parts += [f"## Verified forecasts through {live['through']}",
                  f"{n} of {live['completed']} completed fixtures qualify across {live['calendar_weeks']} calendar weeks. "
                  "Versions cover different matches. Small samples and few weeks can make intervals unstable.",
                  table({"All locks": live["summary"], **live["by_version"]}),
                  f"Draws averaged {draw['mean_probability']:.1%} forecast and {draw['observed']:.1%} observed. "
                  f"Draw was the first pick {draw['picks']} times. A low pick count alone does not measure calibration. "
                  f"Mean goals were {live['expected_goals']:.2f} forecast and {live['actual_goals']:.2f} observed.",
                  "### Goal error by pre-match Elo gap",
                  "Negative values mean the model forecast too few goals per match.",
                  "| Elo points | Live matches | Live error | Holdout matches | Holdout error |\n"
                  "|---|---:|---:|---:|---:|"]
        for key, stats in live["segments"]["elo_gap"].items():
            prior = test["segments"]["elo_gap"].get(key)
            if prior:
                parts[-1] += (f"\n| {key} | {stats['n']} | {stats['total_bias']:+.2f} | "
                              f"{prior['n']} | {prior['total_bias']:+.2f} |")
        parts += ["### Retrospective checks on saved inputs",
                  "These models were fitted after the fact using earlier seasons. The locks lack opponent-adjusted "
                  "form inputs. Only the simpler alternatives can be reconstructed from them.",
                  table(live["retrospective"])]
        trials = live["trials"]
        if "coverage" in trials:
            c = trials["coverage"]
            parts += ["### Prospective challengers",
                      f"{c['completed']} settled, {c['pending']} pending and {c['changed']} changed trial records. "
                      "Stages can cover the same match and differ in lead time."]
            for name, group in trials["matched"].items():
                diff = group["paired"]["joint_objective"][name]
                parts.append(f"- {name} on {diff['n']} common matches, joint loss difference {interval(diff)}")
        market = live["market_timed"]
        if market["n"]:
            scores = market["scores"]
            parts.append(f"On {market['n']} fixtures with timed quotes, production outcome loss was "
                         f"{scores['production']['outcome_loss']:.4f} versus bookmakers at "
                         f"{scores['market']['outcome_loss']:.4f}.")
        else:
            parts.append("No verified production fixtures had a qualifying bookmaker quote at forecast time.")
    focus = {"League average": "league", "Elo": "elo", "Form": "form", "Recency-weighted form": "recent_form"}
    parts += ["## Walk-forward evidence",
              f"{h['training_only']} seeds training. Each of the next {len(h['seasons'])} seasons uses only "
              "earlier seasons. The recency-weighted model gives older training matches less weight.",
              table({k: h["pooled"][v] for k, v in focus.items()}),
              "### Evaluation weighted toward recent seasons",
              f"Each extra {report['half_life_seasons']} seasons of age halves the evaluation weight.",
              table({k: h["recent_weighted"][v] for k, v in focus.items()}),
              f"Across the full replay, form ranked a draw first {h['form']['calibration']['draw']['picks']} "
              f"times. Its mean draw probability was {h['form']['calibration']['draw']['mean_probability']:.1%}, "
              f"compared with {h['form']['calibration']['draw']['observed']:.1%} observed.",
              "### Change in pooled joint loss versus form",
              "Positive values favour retaining the full form model.",
              "\n".join(f"- {k.replace('without_', 'Omit ')} {interval(v)}"
                        for k, v in h["paired_vs_form"]["joint_objective"].items()
                        if k.startswith("without_") or k == "recent_form"),
              "### XGBoost feature checks",
              "Mean absolute TreeSHAP describes influence on raw margins. Positive permutation loss means "
              "shuffling the feature worsened calibrated outcome forecasts. Correlated inputs complicate interpretation.",
              "| Holdout feature | TreeSHAP | Permutation loss change |\n|---|---:|---:|"]
    for k, v in list(test["xgb_explanation"]["features"].items())[:5]:
        parts[-1] += f"\n| {k} | {v['mean_absolute_shap']:.4f} | {v['permutation_loss_change']:+.4f} |"
    market = h["market_untimed"]
    if market["n"]:
        scores = market["scores"]
        parts += ["### Separate bookmaker benchmark",
                  f"Across {market['n']} matched fixtures, bookmaker outcome loss was "
                  f"{scores['market']['outcome_loss']:.4f} versus form at {scores['form']['outcome_loss']:.4f}. "
                  "Historical odds have no reliable observation time. They may contain later information."]
    parts += ["## Interpretation",
              "The paired intervals use 2,000 calendar-week resamples within seasons. These exploratory comparisons "
              "have no multiple-testing adjustment. Confirm candidates on prospective matched fixtures before promotion. "
              "Manager changes lack a dated data source. Congestion reflects league fixtures only."]
    return "\n\n".join(parts) + "\n"
