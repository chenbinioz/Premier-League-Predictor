# Scoreline calibration

The study covers 1,140 fixtures across 2023/24, 2024/25, 2025/26. Each adjustment redistributes probability among scores within home wins, draws and away wins. The probabilities of the three outcomes stay fixed.

| Method | Score log loss | Score Brier | Goal bias | First pick probability | Exact | Top 3 |
|---|---:|---:|---:|---:|---:|---:|
| Form | 2.97578 | 0.93599 | -0.148 | 11.73% | 11.93% | 30.09% |
| Season scoring rate | 2.96972 | 0.93535 | -0.061 | 11.49% | 11.49% | 29.47% |
| Four-plus goals | 2.97037 | 0.93552 | -0.098 | 11.44% | 11.75% | 30.35% |
| Temperature | 2.97612 | 0.93595 | -0.129 | 11.63% | 12.02% | 30.09% |
| Individual scores | 2.97606 | 0.93601 | -0.130 | 11.69% | 11.84% | 29.30% |

Lower log loss and Brier scores are better. Goal bias is forecast minus observed goals per match. First pick probability averages the probability assigned to each leading score. Exact measures how often it occurred. Agreement of these averages can hide errors within probability bands.

## Changes from form

The season adjustment changed score log loss by -0.0061 (95% interval -0.0116 to -0.0008) and score Brier by -0.0006 (95% interval -0.0011 to -0.0001). The exploratory four-plus adjustment changed score log loss by -0.0054 (95% interval -0.0117 to +0.0002).

| Season | Form loss | Season adjustment minus form | Four-plus minus form | Observed 4+ | Form expected 4+ | Season expected 4+ |
|---|---:|---:|---:|---:|---:|---:|
| 2023/24 | 3.08368 | -0.02129 | -0.01943 | 166 | 124.0 | 144.0 |
| 2024/25 | 2.96697 | +0.00065 | +0.00111 | 130 | 122.7 | 129.0 |
| 2025/26 | 2.87668 | +0.00246 | +0.00210 | 108 | 114.6 | 110.8 |

## Which scores were misestimated?

Form ranked 1–1 first 715 times. Adding its 1–1 probabilities gives 123.1 expected draws of that score, compared with 130 observed. A frequent first pick alone gives no reason to suppress that score.

| Event | Observed | Form expected | Season expected | Four-plus method expected |
|---|---:|---:|---:|---:|
| 0-0 | 54 | 68.5 | 64.6 | 67.1 |
| 1-0 | 73 | 103.5 | 97.7 | 100.9 |
| 0-1 | 77 | 87.4 | 82.7 | 85.3 |
| 1-1 | 130 | 123.1 | 122.1 | 120.6 |
| 2-1 | 101 | 93.3 | 92.6 | 90.9 |
| 1-2 | 80 | 79.1 | 78.8 | 77.2 |
| 2-2 | 84 | 55.8 | 58.8 | 59.0 |
| 4+ | 404 | 361.4 | 383.8 | 380.9 |
| 5+ | 194 | 182.8 | 199.6 | 192.8 |

Expected counts sum the probabilities across fixtures. The 4+ and 5+ rows count total goals and overlap the individual scores.

### Reliability of the season adjustment for four or more goals

| Forecast band | Matches | Mean forecast | Observed |
|---|---:|---:|---:|
| 20%–30% | 384 | 27.30% | 32.03% |
| 30%–40% | 591 | 34.17% | 34.69% |
| 40%–50% | 125 | 43.52% | 44.00% |
| 50%–100% | 40 | 56.55% | 52.50% |

## Production comparison on 2025/26

Only these 380 matches use the approved model `603f94bdcd0988c9`. Production uses neural scores and blended outcome probabilities. Every alternative below keeps the approved blended outcomes. The form row uses form probabilities within each result. Compare season and four-plus with this row to isolate the extra adjustment.

| Method | Score log loss | Score Brier | Goal bias | First pick probability | Exact | Top 3 |
|---|---:|---:|---:|---:|---:|---:|
| Production | 2.93843 | 0.93580 | -0.111 | 12.90% | 11.58% | 31.32% |
| Neural scores rescaled to the blend | 2.92832 | 0.93522 | -0.103 | 13.06% | 9.74% | 30.79% |
| Form | 2.90066 | 0.93260 | +0.026 | 12.38% | 11.58% | 28.95% |
| Season scoring rate | 2.90313 | 0.93312 | -0.019 | 12.58% | 11.84% | 28.95% |
| Four-plus goals | 2.90276 | 0.93303 | -0.038 | 12.78% | 12.11% | 28.95% |

Form with fixed production outcomes changed score loss by -0.0378 (95% interval -0.0646 to -0.0102) versus production.

## Method and limitations

Form trains on completed earlier seasons starting in 2015/16. The historical forecast cutoff is 24 hours before kickoff with a three-hour result delay. At each cutoff, current-season goals are averaged with 100 matches at the historical league mean. Each score gets a multiplier equal to the change in scoring rate raised to its goal total. The four-plus variant uses the change in odds of at least four goals and adjusts only that group before normalisation.

Temperature rescales the concentration of the grid. Individual score ratios use 100 pseudo-counts and cover totals up to five goals. Both use only earlier seasons’ out-of-season predictions.

These seasons have been examined in earlier experiments. The four-plus variant was added after reviewing the season adjustment. Intervals resample paired calendar weeks within seasons 2,000 times. They do not account for model selection or future shifts between seasons. Keep both adjustments in prospective trials pending new results.

[Full metrics, probability bands and paired intervals](score_calibration.json)
