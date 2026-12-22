# Joint scoreline trials

Across 1,140 fixtures, the equal mixture changed correct first picks by +11 and correct top-three lists by -5 versus the season adjustment. The score log loss interval includes zero. Keep the model in prospective trials.

## Historical forecasts with form outcome probabilities

| Model | Exact picks | Exact rate | Top 3 | Score log loss | Score Brier |
|---|---:|---:|---:|---:|---:|
| Form | 136 | 11.93% | 30.09% | 2.97578 | 0.93599 |
| Season adjustment | 131 | 11.49% | 29.47% | 2.96972 | 0.93535 |
| Historical groups | 127 | 11.14% | 29.65% | 2.97112 | 0.93556 |
| Historical groups with slope | 127 | 11.14% | 29.65% | 2.97112 | 0.93555 |
| Shared update | 136 | 11.93% | 29.21% | 2.97191 | 0.93519 |
| Update by result | 141 | 12.37% | 29.04% | 2.97401 | 0.93539 |
| Previous season carried over | 134 | 11.75% | 29.82% | 2.97166 | 0.93508 |
| Equal mixture | 142 | 12.46% | 29.04% | 2.96928 | 0.93508 |

All methods keep each fixture’s home, draw and away probabilities fixed. Lower log loss and Brier scores indicate better probability forecasts. First picks and top-three lists measure ranking.

## Calibration by event

Expected counts sum each event’s forecast probability across matches. A 0–0 gives both teams a clean sheet. The event rows overlap.

| Event | Observed | Season expected | Update by result | Carry over | Equal mixture |
|---|---:|---:|---:|---:|---:|
| Both teams score | 665 | 619.0 | 628.4 | 639.7 | 629.3 |
| Home clean sheet | 284 | 331.4 | 316.3 | 305.6 | 318.5 |
| Away clean sheet | 245 | 254.2 | 258.5 | 253.6 | 253.9 |
| Both teams score at least two | 200 | 176.5 | 173.8 | 183.3 | 179.9 |
| Draw of 2–2 or higher | 95 | 73.4 | 73.0 | 77.5 | 75.5 |
| 0–0 | 54 | 64.6 | 63.2 | 58.8 | 61.7 |
| 1–0 | 73 | 97.7 | 95.5 | 92.9 | 95.3 |
| 0–1 | 77 | 82.7 | 87.2 | 87.0 | 84.8 |
| 1–1 | 130 | 122.1 | 124.0 | 123.8 | 123.0 |
| 2–2 | 84 | 58.8 | 59.4 | 63.1 | 61.0 |

## Equal mixture minus season adjustment

The paired 95% intervals use 2,000 resamples of calendar weeks within each season. Positive changes favour the mixture for hit rates. Negative changes favour it for losses.

| Measure | Change (95% interval) |
|---|---:|
| Exact rate in percentage points | +0.96491 (+0.08928 to +1.84104) |
| Top 3 in percentage points | -0.43860 (-1.56128 to +0.63990) |
| Score log loss | -0.00044 (-0.00330 to +0.00245) |
| Score Brier | -0.00027 (-0.00062 to +0.00008) |
| Both teams score Brier | -0.00106 (-0.00192 to -0.00019) |
| Home clean sheet Brier | -0.00100 (-0.00184 to -0.00017) |
| Away clean sheet Brier | +0.00008 (-0.00024 to +0.00040) |
| Draw of 2–2 or higher Brier | -0.00002 (-0.00012 to +0.00007) |

## Season breakdown

| Season | Season exact | Mixture exact | Season log loss | Mixture log loss |
|---|---:|---:|---:|---:|
| 2023/24 | 10.26% | 12.11% | 3.06239 | 3.06561 |
| 2024/25 | 11.84% | 12.63% | 2.96763 | 2.96290 |
| 2025/26 | 12.37% | 12.63% | 2.87914 | 2.87934 |

## Approved outcome probabilities on 2025/26

The approved forecast uses its existing neural score grid. The alternatives use the approved blend’s outcome probabilities on the same 380 matches. Compare with the season adjustment here to isolate the joint calibration effect.

| Model | Exact picks | Exact rate | Top 3 | Score log loss | Score Brier |
|---|---:|---:|---:|---:|---:|
| Approved forecast | 44 | 11.58% | 31.32% | 2.93843 | 0.93580 |
| Form | 44 | 11.58% | 28.95% | 2.90066 | 0.93260 |
| Season adjustment | 45 | 11.84% | 28.95% | 2.90313 | 0.93312 |
| Historical groups | 44 | 11.58% | 28.95% | 2.90361 | 0.93312 |
| Historical groups with slope | 44 | 11.58% | 28.68% | 2.90356 | 0.93312 |
| Shared update | 39 | 10.26% | 27.89% | 2.90424 | 0.93296 |
| Update by result | 41 | 10.79% | 28.68% | 2.90633 | 0.93308 |
| Previous season carried over | 44 | 11.58% | 30.26% | 2.90537 | 0.93296 |
| Equal mixture | 44 | 11.58% | 29.21% | 2.90333 | 0.93293 |

## How to interpret the trial

The study uses league history from 2015/16. Each season’s form model trains on earlier seasons. Historical cutoffs precede kickoff by 24 hours and results have a three-hour delay. A score falls into one of nine groups given by the result and the lower team's goals (zero, one or at least two). Adjustments preserve the relative probabilities of scores in a group.

Historical groups fit regularised corrections to the season adjustment from earlier seasons’ forecasts. The slope variant also adjusts how strongly the model responds to the initial odds. On 2020/21 through 2022/23, Historical groups had the lower loss of the two (2.97548). The existing season adjustment scored 2.97464.

The adaptive methods update form using current-season counts and the equivalent of 100 historical matches per distribution. Shared update pools results. Update by result estimates separate frequencies for wins, draws and losses. Carry over starts with the previous season’s counts and fades them linearly as matches are played. The equal mixture averages the complete carry-over and season adjustment grids.

These seasons were previously inspected. The adaptive methods and mixture were added after inspecting earlier comparisons. Intervals do not account for this selection. Confirm performance on new fixtures before considering any production change.

Approved version `603f94bdcd0988c9`. [Complete results and paired intervals](joint_scores.json)
