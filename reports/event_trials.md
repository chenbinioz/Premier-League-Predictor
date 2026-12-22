# Independent scoreline and event trials

4,560 fixtures, 116,448 shot records and 98,205 player appearances. The forecast horizon and assumed event publication delay are each 24 hours. Each season uses only earlier seasons for training.

Outcome and exact-score log losses carry equal weight. Lower is better. Each comparison uses the same matches and training seasons as its form baseline. Development ends in 2022/23. The best pair uses the two groups with lowest development loss. Later results are exploratory because prior phases have examined these seasons.

## Decision

No development selection met the joint review rule. Keep the approved production model unchanged.

Among independent models, lightgbm hit 149 exact scores versus 132 for form on 1140 matches. The full distribution matters too. Joint loss was 1.9828 versus 1.9765. The additional grid blends were exploratory follow-ups after examining individual results.

## Independent score distributions

Evaluation covers 2023/24 through 2025/26. Development selected **poisson**.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost | 1140 | 53.07% | 12.11% | 30.79% | 0.9798 | 2.9841 | 1.9819 |
| lightgbm | 1140 | 53.07% | 13.07% | 29.65% | 0.9823 | 2.9834 | 1.9828 |
| xgboost | 1140 | 52.37% | 12.54% | 29.65% | 0.9826 | 2.9832 | 1.9829 |
| neural | 1140 | 52.89% | 11.05% | 29.04% | 0.9833 | 3.0005 | 1.9919 |
| poisson | 1140 | 52.72% | 11.67% | 30.44% | 0.9755 | 2.9797 | 1.9776 |
| bivariate | 1140 | 52.72% | 11.67% | 30.44% | 0.9755 | 2.9797 | 1.9776 |
| negative_binomial | 1140 | 52.72% | 11.67% | 30.44% | 0.9755 | 2.9797 | 1.9776 |
| form | 1140 | 52.72% | 11.58% | 30.18% | 0.9747 | 2.9784 | 1.9765 |
| grid_blend | 1140 | 52.89% | 12.02% | 30.44% | 0.9752 | 2.9784 | 1.9768 |

The exploratory grid blend uses development predictions only to fit weights. catboost 13.0%, neural 0.5%, poisson 22.7%, negative_binomial 22.7%, form 41.2%

Joint loss differences from form with paired 95% intervals

- bivariate +0.001088 (95% interval -0.001766 to +0.003650)
- catboost +0.005427 (95% interval +0.000677 to +0.009947)
- grid_blend +0.000312 (95% interval -0.001214 to +0.001807)
- lightgbm +0.006319 (95% interval +0.000552 to +0.012013)
- negative_binomial +0.001088 (95% interval -0.001630 to +0.004040)
- neural +0.015403 (95% interval +0.006244 to +0.024724)
- poisson +0.001088 (95% interval -0.001626 to +0.003928)
- xgboost +0.006342 (95% interval +0.000478 to +0.012231)

## All six feature groups

Evaluation covers 2023/24 through 2024/25. Development selected **players**.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| shot_quality | 760 | 56.32% | 11.05% | 29.47% | 0.9555 | 3.0239 | 1.9897 |
| set_pieces | 760 | 55.92% | 11.05% | 30.13% | 0.9507 | 3.0288 | 1.9898 |
| style | 760 | 55.66% | 11.45% | 29.61% | 0.9494 | 3.0249 | 1.9871 |
| pressure | 760 | 55.39% | 11.45% | 28.42% | 0.9516 | 3.0255 | 1.9886 |
| keeper | 760 | 55.53% | 11.84% | 30.13% | 0.9496 | 3.0256 | 1.9876 |
| players | 760 | 56.32% | 11.97% | 29.21% | 0.9516 | 3.0299 | 1.9908 |
| best_pair | 760 | 55.53% | 11.45% | 28.95% | 0.9530 | 3.0287 | 1.9908 |
| all_features | 760 | 56.18% | 11.18% | 26.32% | 0.9581 | 3.0282 | 1.9932 |
| form | 760 | 55.13% | 11.71% | 30.00% | 0.9497 | 3.0259 | 1.9878 |
| grid_blend | 760 | 55.53% | 11.97% | 28.95% | 0.9513 | 3.0234 | 1.9873 |

The selected pair combines players and pressure.

The exploratory grid blend uses development predictions only to fit weights. shot_quality 19.6%, pressure 41.3%, players 39.1%

Joint loss differences from form with paired 95% intervals

- all_features +0.005351 (95% interval -0.003729 to +0.014141)
- best_pair +0.003019 (95% interval -0.001357 to +0.007322)
- grid_blend -0.000483 (95% interval -0.003911 to +0.002863)
- keeper -0.000185 (95% interval -0.002145 to +0.001643)
- players +0.002970 (95% interval -0.000204 to +0.006153)
- pressure +0.000749 (95% interval -0.004215 to +0.005267)
- set_pieces +0.001955 (95% interval -0.000849 to +0.005007)
- shot_quality +0.001893 (95% interval -0.005738 to +0.009431)
- style -0.000664 (95% interval -0.001990 to +0.000599)

## Full shot history

Evaluation covers 2023/24 through 2025/26. Development selected **form**.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| shot_quality | 1140 | 53.60% | 12.02% | 29.30% | 0.9787 | 2.9754 | 1.9770 |
| set_pieces | 1140 | 53.25% | 11.58% | 29.74% | 0.9759 | 2.9816 | 1.9787 |
| style | 1140 | 52.54% | 11.93% | 29.74% | 0.9747 | 2.9786 | 1.9767 |
| best_pair | 1140 | 53.25% | 11.49% | 29.65% | 0.9759 | 2.9815 | 1.9787 |
| all_features | 1140 | 53.95% | 11.58% | 28.33% | 0.9811 | 2.9804 | 1.9807 |
| form | 1140 | 52.72% | 11.58% | 30.18% | 0.9747 | 2.9784 | 1.9765 |
| grid_blend | 1140 | 52.81% | 11.93% | 30.18% | 0.9748 | 2.9760 | 1.9754 |

The selected pair combines style and set_pieces.

The exploratory grid blend uses development predictions only to fit weights. shot_quality 17.7%, form 82.3%

Joint loss differences from form with paired 95% intervals

- all_features +0.004209 (95% interval -0.002263 to +0.011033)
- best_pair +0.002190 (95% interval +0.000069 to +0.004263)
- grid_blend -0.001087 (95% interval -0.002293 to -0.000003)
- set_pieces +0.002230 (95% interval +0.000057 to +0.004488)
- shot_quality +0.000502 (95% interval -0.005509 to +0.006845)
- style +0.000141 (95% interval -0.000800 to +0.001106)

## Player and shot history

Evaluation covers 2023/24 through 2025/26. Development selected **players**.

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| keeper | 1140 | 52.89% | 11.93% | 30.61% | 0.9741 | 2.9769 | 1.9755 |
| players | 1140 | 53.42% | 12.11% | 30.26% | 0.9752 | 2.9787 | 1.9769 |
| shot_quality | 1140 | 54.21% | 11.58% | 29.56% | 0.9782 | 2.9760 | 1.9771 |
| set_pieces | 1140 | 53.25% | 11.49% | 30.18% | 0.9749 | 2.9793 | 1.9771 |
| style | 1140 | 53.07% | 11.67% | 30.35% | 0.9740 | 2.9762 | 1.9751 |
| best_pair | 1140 | 53.42% | 12.11% | 30.35% | 0.9752 | 2.9791 | 1.9772 |
| all_features | 1140 | 54.04% | 11.49% | 28.33% | 0.9807 | 2.9836 | 1.9822 |
| form | 1140 | 52.54% | 11.93% | 30.53% | 0.9739 | 2.9758 | 1.9749 |
| grid_blend | 1140 | 53.77% | 11.93% | 29.91% | 0.9751 | 2.9754 | 1.9753 |

The selected pair combines players and style.

The exploratory grid blend uses development predictions only to fit weights. players 58.3%, shot_quality 23.3%, form 10.9%, best_pair 7.5%

Joint loss differences from form with paired 95% intervals

- all_features +0.007286 (95% interval +0.000662 to +0.014118)
- best_pair +0.002294 (95% interval -0.000358 to +0.004858)
- grid_blend +0.000390 (95% interval -0.002147 to +0.002812)
- keeper +0.000618 (95% interval -0.000809 to +0.002072)
- players +0.002067 (95% interval -0.000298 to +0.004492)
- set_pieces +0.002208 (95% interval -0.000334 to +0.004718)
- shot_quality +0.002246 (95% interval -0.003252 to +0.007951)
- style +0.000201 (95% interval -0.000817 to +0.001214)

## Exact-score hit rates for independent models

Percentage-point differences from form with paired 95% intervals

- bivariate +0.09 points (-0.61 to +0.78)
- catboost +0.53 points (-0.44 to +1.51)
- grid_blend +0.44 points (-0.08 to +0.97)
- lightgbm +1.49 points (+0.27 to +2.67)
- negative_binomial +0.09 points (-0.58 to +0.74)
- neural -0.53 points (-2.05 to +1.01)
- poisson +0.09 points (-0.53 to +0.75)
- xgboost +0.96 points (-0.18 to +2.21)

## Scope and limitations

The neural network learns all 169 probabilities together. Boosted regressors learn a goal rate for each side. The statistical models estimate dispersion and shared scoring from training results. All match outcome probabilities are sums of score probabilities.

The keeper estimate uses past full-match saves and goals conceded. Post-shot xG is unavailable. Player projections use prior appearances and same-role replacement estimates. The historical archive lacks timestamped injuries and pre-match lineup announcements. Pressing data ends in 2024/25.

The review rule requires the development choice to beat form on both later losses with the upper paired joint-loss bound below zero. The 2,000 week-block resamples have no multiple-testing adjustment. Any production change requires separate manual approval.

Sources include Understat via [xGTables](https://www.xgtables.io/understat-data/), [Douglas BC](https://github.com/douglasbc/scraping-understat-dataset) and [the team archive](https://huggingface.co/datasets/ganendraditya/understat-data), plus [Football-Data](https://www.football-data.co.uk/englandm.php) for results.
