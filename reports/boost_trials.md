# Boosted model and ensemble trials

Selection on 2024/25 favoured **form_raw**. The highest outcome accuracy on 2025/26 came from **lightgbm_sigmoid**. Production remains under manual approval.

## Evaluation on 2025/26

| Forecast | Matches | Outcome | Exact | Top 3 | Outcome loss | Score loss | Joint loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| form_raw | 380 | 47.89% | 12.37% | 31.32% | 1.0227 | 2.8767 | 1.9497 |
| catboost_sigmoid | 380 | 48.68% | 10.79% | 30.00% | 1.0369 | 2.8909 | 1.9639 |
| lightgbm_sigmoid | 380 | 49.21% | 11.84% | 30.53% | 1.0314 | 2.8855 | 1.9584 |
| xgboost_sigmoid | 380 | 48.68% | 11.84% | 29.74% | 1.0341 | 2.8881 | 1.9611 |
| fixed_raw | 380 | 47.63% | 11.58% | 31.05% | 1.0257 | 2.8797 | 1.9527 |
| dynamic_sigmoid | 380 | 48.95% | 12.11% | 29.47% | 1.0291 | 2.8831 | 1.9561 |
| stack_sigmoid | 380 | 48.68% | 11.32% | 29.74% | 1.0290 | 2.8830 | 1.9560 |
| production | 380 | 47.63% | 11.58% | 31.32% | 1.0466 | 2.9384 | 1.9925 |

Outcome and exact-score log losses receive equal weight. Lower values are better. For each outcome, the form model supplies the relative probabilities of possible scorelines. Reweighting those three groups makes the grid agree with the outcome forecast. Consequently, these challengers change how much mass goes to wins and draws, while the score mix within each group stays fixed.

### Paired joint loss differences from uncalibrated form

- catboost_sigmoid +0.0142 (95% interval +0.0015 to +0.0287)
- dynamic_sigmoid +0.0065 (95% interval -0.0031 to +0.0165)
- fixed_raw +0.0031 (95% interval -0.0011 to +0.0073)
- lightgbm_sigmoid +0.0088 (95% interval -0.0017 to +0.0195)
- production +0.0429 (95% interval +0.0228 to +0.0639)
- stack_sigmoid +0.0063 (95% interval -0.0035 to +0.0164)
- xgboost_sigmoid +0.0114 (95% interval -0.0021 to +0.0256)

Negative values favour the listed model. Intervals resample calendar weeks 2,000 times. These comparisons are exploratory and the evaluation season has been inspected in earlier phases.

## Local search

| Model | Attempts | Completed | Pruned | Best tuning joint loss |
|---|---:|---:|---:|---:|
| catboost | 50 | 28 | 22 | 1.95155 |
| lightgbm | 50 | 35 | 15 | 1.95024 |
| xgboost | 66 | 39 | 27 | 1.95287 |

The tuning seasons were 2018/19, 2019/20, 2020/21. Each base model was refitted on all earlier seasons. Ensemble training used 2021/22, 2022/23. Calibration used 2023/24. All 21 combinations were ranked on 2024/25 before the evaluation season was scored.

Fixed weights were form 61.3%, catboost 0.0%, lightgbm 0.0%, xgboost 38.7%.

Dynamic weights use the signed and absolute Elo gap, expected total from the shot proxy and each club’s congestion flag. Stacking uses regularised multinomial regression on log odds.

### Calibration selection by joint loss

| Forecast | Raw | Temperature | Sigmoid | Selected |
|---|---:|---:|---:|---|
| form | 1.97381 | 1.97834 | 1.97692 | raw |
| catboost | 1.98896 | 1.99588 | 1.98846 | sigmoid |
| lightgbm | 1.99719 | 2.00414 | 1.99073 | sigmoid |
| xgboost | 1.99616 | 2.00091 | 1.98976 | sigmoid |
| fixed | 1.98058 | 1.98565 | 1.98098 | raw |
| dynamic | 1.98341 | 1.98906 | 1.98302 | sigmoid |
| stack | 1.98293 | 1.98714 | 1.98229 | sigmoid |

On 380 matches, the separate bookmaker outcome loss was 1.0185. Historical quote times are unknown. Odds were excluded from training and model selection.

## Prospective evaluation

Trial version `6d49ed57d1eef47e7f844192177d322dec4658c70faae246ae84516b52369108` uses base learners refitted through the end of 2025/26. The daily job will record forecasts for new early-stage fixtures. Use paired results against early form and production to assess readiness for promotion.
