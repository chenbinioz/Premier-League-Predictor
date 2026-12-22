# Match outcome and exact score trials

Trial only. The form reference uses the same historical data as the specialist models. Production is evaluated separately on shared pre-match forecasts.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Form | 1140 | 52.72% | 11.93% | 30.09% | 0.9740 | 2.9758 | 1.9749 |
| CatBoost | 1140 | 53.51% | 9.65% | 28.51% | 0.9937 | 2.9954 | 1.9946 |
| Baseline LightGBM | 1140 | 52.46% | 12.11% | 29.12% | 0.9814 | 2.9838 | 1.9826 |
| Tuned LightGBM | 1140 | 53.42% | 10.44% | 29.56% | 0.9809 | 3.0010 | 1.9910 |
| Combined | 1140 | 53.51% | 11.05% | 29.82% | 0.9777 | 2.9794 | 1.9786 |

Outcome and exact show the fraction of correct first picks. Top 3 counts matches where any of the three most probable scores was correct. Joint loss averages the two log losses. Lower losses mean more probability went to the results that occurred.

## What changed

Compared with form, the combined forecast changed the number of correct outcomes by +9 and correct scores by -10. The change in joint loss was +0.0037 (95% interval +0.0006 to +0.0068).

Tuned LightGBM picked 119 exact scores correctly. The existing fixed settings picked 138. The change in hit rate as a proportion was -0.0167 (95% interval -0.0287 to -0.0026). The fixed settings were added as a comparison after inspecting the tuned results.

Intervals use 2,000 paired resamples of calendar weeks within seasons. Earlier experiments also examined these seasons. Use new fixtures to check whether any gains persist.

## How the models were tested

Each season uses only earlier seasons for training. The replay uses the standard history from 2015/16, a 24-hour forecasting horizon and a three-hour delay for results. The event study used supplemental history from 2014/15. Compare models within each study. No odds enter these forecasts.

During 2018/19, 2019/20, 2020/21, CatBoost optimised correct outcomes over 66 attempts. LightGBM optimised exact scores over 50 attempts using separate home and away goal rates. Log loss breaks ties in the number of correct picks.

Predictions from 2021/22, 2022/23 determined the mixture by minimising log loss. CatBoost supplies 35.09% of the combined outcome probabilities. Tuned LightGBM supplies 2.82% of the score probabilities conditional on each outcome. Form supplies the balance in each case. The standalone CatBoost row uses form for scores within each outcome.

## Season results

### 2023/24

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Form | 380 | 58.42% | 11.32% | 27.37% | 0.9187 | 3.0837 | 2.0012 |
| CatBoost | 380 | 59.74% | 9.21% | 26.05% | 0.9319 | 3.0969 | 2.0144 |
| Baseline LightGBM | 380 | 57.89% | 11.05% | 27.63% | 0.9357 | 3.1019 | 2.0188 |
| Tuned LightGBM | 380 | 58.68% | 8.68% | 27.11% | 0.9356 | 3.1216 | 2.0286 |
| Combined | 380 | 59.74% | 10.79% | 27.11% | 0.9199 | 3.0848 | 2.0023 |

### 2024/25

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Form | 380 | 51.84% | 12.11% | 31.58% | 0.9806 | 2.9670 | 1.9738 |
| CatBoost | 380 | 52.37% | 9.74% | 29.21% | 1.0012 | 2.9875 | 1.9943 |
| Baseline LightGBM | 380 | 51.84% | 12.11% | 28.68% | 0.9867 | 2.9702 | 1.9784 |
| Tuned LightGBM | 380 | 53.95% | 11.32% | 29.74% | 0.9795 | 2.9852 | 1.9824 |
| Combined | 380 | 52.63% | 11.58% | 30.79% | 0.9848 | 2.9710 | 1.9779 |

### 2025/26

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Form | 380 | 47.89% | 12.37% | 31.32% | 1.0227 | 2.8767 | 1.9497 |
| CatBoost | 380 | 48.42% | 10.00% | 30.26% | 1.0479 | 2.9020 | 1.9750 |
| Baseline LightGBM | 380 | 47.63% | 13.16% | 31.05% | 1.0217 | 2.8794 | 1.9505 |
| Tuned LightGBM | 380 | 47.63% | 11.32% | 31.84% | 1.0276 | 2.8961 | 1.9618 |
| Combined | 380 | 48.16% | 10.79% | 31.58% | 1.0284 | 2.8825 | 1.9555 |

Trial bundle `3a74a4d50fe0b42491cb4eb27e140ca4387d2d7694be77e4190d6e0ddf47503e`. [Parameters and paired comparisons](target_trials.json)
