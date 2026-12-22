# Prediction diagnostics

Approved version `603f94bdcd0988c9`. Promotion requires manual approval. Joint loss gives equal weight to outcome and exact-score log loss. Lower losses are better. The outcome also contributes to score probability, so review both components.

## Production comparison on 2025/26

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Production | 380 | 47.63% | 11.58% | 31.32% | 1.0466 | 2.9384 | 1.9925 |
| Form, same base dates | 380 | 48.42% | 12.37% | 32.11% | 1.0228 | 2.8783 | 1.9505 |
| Form, expanding window | 380 | 47.89% | 12.37% | 31.32% | 1.0227 | 2.8767 | 1.9497 |
| Elo | 380 | 47.89% | 12.37% | 27.89% | 1.0287 | 2.8839 | 1.9563 |

The fixed comparison trains the form model on 2660 matches from 2016-08-13 to 2023-05-28. Production also used later calibration and blend seasons. Both forecasts use a historical 24-hour replay. The season has already been inspected.

Form with the same base dates minus production on paired matches

- Outcome loss -0.0239 (95% interval -0.0394 to -0.0089)
- Score loss -0.0602 (95% interval -0.0910 to -0.0297)
- Joint loss -0.0420 (95% interval -0.0623 to -0.0215)

## Verified forecasts through 2026-12-14

50 of 150 completed fixtures qualify across 6 calendar weeks. Versions cover different matches. Small samples and few weeks can make intervals unstable.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| All locks | 50 | 40.00% | 4.00% | 24.00% | 1.1228 | 3.2858 | 2.2043 |
| 603f94bdcd0988c9 | 40 | 37.50% | 5.00% | 20.00% | 1.1668 | 3.3466 | 2.2567 |
| b584fdc8f614a781 | 10 | 50.00% | 0.00% | 40.00% | 0.9471 | 3.0423 | 1.9947 |

Draws averaged 23.5% forecast and 32.0% observed. Draw was the first pick 0 times. A low pick count alone does not measure calibration. Mean goals were 2.70 forecast and 3.08 observed.

### Goal error by pre-match Elo gap

Negative values mean the model forecast too few goals per match.

| Elo points | Live matches | Live error | Holdout matches | Holdout error |
|---|---:|---:|---:|---:|
| 0-50 | 15 | -1.11 | 124 | -0.30 |
| 51-150 | 31 | -0.11 | 186 | -0.04 |
| over 150 | 4 | +0.32 | 70 | +0.03 |

### Retrospective checks on saved inputs

These models were fitted after the fact using earlier seasons. The locks lack opponent-adjusted form inputs. Only the simpler alternatives can be reconstructed from them.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| league | 50 | 42.00% | 10.00% | 22.00% | 1.0937 | 3.1914 | 2.1425 |
| elo | 50 | 42.00% | 6.00% | 18.00% | 1.0887 | 3.1749 | 2.1318 |
| elo_proxy | 50 | 42.00% | 6.00% | 16.00% | 1.0891 | 3.1653 | 2.1272 |

### Prospective challengers

0 settled, 32 pending and 0 changed trial records. Stages can cover the same match and differ in lead time.

No verified production fixtures had a qualifying bookmaker quote at forecast time.

## Walk-forward evidence

2015/16 seeds training. Each of the next 10 seasons uses only earlier seasons. The recency-weighted model gives older training matches less weight.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| League average | 3800 | 44.63% | 10.89% | 27.95% | 1.0658 | 3.0808 | 2.0733 |
| Elo | 3800 | 53.82% | 11.82% | 30.61% | 0.9709 | 2.9483 | 1.9596 |
| Form | 3800 | 54.08% | 11.76% | 31.79% | 0.9671 | 2.9409 | 1.9540 |
| Recency-weighted form | 3800 | 54.16% | 11.79% | 31.50% | 0.9675 | 2.9407 | 1.9541 |

### Evaluation weighted toward recent seasons

Each extra 3 seasons of age halves the evaluation weight.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| League average | 3800 | 43.81% | 11.17% | 27.72% | 1.0700 | 3.0768 | 2.0734 |
| Elo | 3800 | 52.83% | 11.93% | 29.81% | 0.9812 | 2.9593 | 1.9702 |
| Form | 3800 | 53.04% | 11.88% | 31.24% | 0.9762 | 2.9511 | 1.9636 |
| Recency-weighted form | 3800 | 53.13% | 11.87% | 31.10% | 0.9766 | 2.9508 | 1.9637 |

Across the full replay, form ranked a draw first 0 times. Its mean draw probability was 22.6%, compared with 23.2% observed.

### Change in pooled joint loss versus form

Positive values favour retaining the full form model.

- recent_form +0.0001 (95% interval -0.0005 to +0.0008)
- Omit Adjusted_Attack_Diff_10 +0.0010 (95% interval -0.0013 to +0.0033)
- Omit Adjusted_Defense_Diff_10 +0.0028 (95% interval +0.0010 to +0.0047)
- Omit Elo_Diff +0.0313 (95% interval +0.0224 to +0.0404)
- Omit Expected_Match_xG +0.0011 (95% interval -0.0001 to +0.0023)

### XGBoost feature checks

Mean absolute TreeSHAP describes influence on raw margins. Positive permutation loss means shuffling the feature worsened calibrated outcome forecasts. Correlated inputs complicate interpretation.

| Holdout feature | TreeSHAP | Permutation loss change |
|---|---:|---:|
| Elo_Diff | 0.1627 | +0.0559 |
| Home_Elo | 0.0523 | -0.0002 |
| Away_Elo | 0.0303 | -0.0020 |
| Corner_Diff_roll5 | 0.0269 | -0.0039 |
| Expected_Match_xG | 0.0152 | -0.0008 |

### Separate bookmaker benchmark

Across 3800 matched fixtures, bookmaker outcome loss was 0.9527 versus form at 0.9671. Historical odds have no reliable observation time. They may contain later information.

## Interpretation

The paired intervals use 2,000 calendar-week resamples within seasons. These exploratory comparisons have no multiple-testing adjustment. Confirm candidates on prospective matched fixtures before promotion. Manager changes lack a dated data source. Congestion reflects league fixtures only.
