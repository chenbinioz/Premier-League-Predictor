# Form model trials

Each season uses earlier seasons for training. Outcome and scoreline log loss carry equal weight. Lower losses are better. All forecasts are independent of bookmaker odds.

## Team forecasts

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| draws | 3800 | 54.03% | 11.97% | 31.61% | 0.9680 | 2.9418 | 1.9549 |
| form | 3800 | 54.08% | 11.76% | 31.79% | 0.9671 | 2.9409 | 1.9540 |
| levels | 3800 | 54.05% | 11.61% | 31.53% | 0.9674 | 2.9399 | 1.9537 |
| totals | 3800 | 54.08% | 11.92% | 31.29% | 0.9676 | 2.9403 | 1.9540 |

Form uses Elo, a shot-quality proxy and opponent-adjusted attack and defence differences. Levels adds both clubs’ combined attack and defence ratings. Totals models the total goal rate and retains the form scoring shares. Draws adjusts the diagonal of the score grid using fitted draw odds.

## Matches within 50 Elo points

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| draws | 1218 | 43.27% | 12.40% | 31.28% | 1.0731 | 2.9450 | 2.0091 |
| form | 1218 | 43.43% | 11.82% | 31.12% | 1.0729 | 2.9448 | 2.0088 |
| levels | 1218 | 43.51% | 11.74% | 30.95% | 1.0738 | 2.9448 | 2.0093 |
| totals | 1218 | 43.43% | 11.82% | 31.20% | 1.0734 | 2.9451 | 2.0093 |

Negative goal error means too few goals were forecast. The Brier score measures draw probability error. Total loss scores the probability assigned to the observed goal total.

| Forecast | Mean goal error | Draw Brier | Total loss | Change in joint loss vs form |
|---|---:|---:|---:|---:|
| draws | -0.0555 | 0.19651 | 1.85754 | +0.0003 (95% interval -0.0026 to +0.0033) |
| form | -0.0396 | 0.19638 | 1.85785 | Reference |
| levels | -0.0525 | 0.19662 | 1.85804 | +0.0005 (95% interval -0.0016 to +0.0025) |
| totals | -0.0515 | 0.19662 | 1.85823 | +0.0004 (95% interval -0.0013 to +0.0022) |

## Projected lineups

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| blend | 987 | 53.09% | 11.35% | 28.67% | 0.9770 | 2.9935 | 1.9853 |
| control | 987 | 51.77% | 11.14% | 28.47% | 0.9794 | 2.9949 | 1.9871 |
| form | 987 | 52.08% | 11.25% | 28.98% | 0.9777 | 2.9977 | 1.9877 |
| squad | 987 | 53.09% | 11.55% | 28.88% | 0.9804 | 3.0026 | 1.9915 |

The squad model uses prior player appearances and projected starters. Blend averages its score grid with the full-history form grid. Control replaces the squad model with form fitted on the same shorter player archive. Only fixtures covered by both sources enter this comparison.

Blend minus form in joint loss was -0.0025 (95% interval -0.0077 to +0.0024). Blend minus control was -0.0019 (95% interval -0.0053 to +0.0018).

Historical projections exclude current-fixture starter flags. Availability reports and confirmed XIs are evaluated prospectively in separate stages. Each stage has its own form forecast for comparison.

## Review

Intervals resample calendar weeks within seasons 2,000 times. These are exploratory comparisons across multiple models. An interval crossing zero leaves the direction of the change uncertain. All production changes require manual review.
