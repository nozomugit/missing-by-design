# Missing by Design — Unequal Missingness Benchmark

**When data are missing, whose data are missing?**

A reproducible synthetic tabular benchmark for imputation under group-dependent missing-not-at-random (MNAR) measurement loss. Created by Nozomu Kubota (2026).

## Join the $1,000 Kaggle challenge

- [Competition](https://www.kaggle.com/competitions/missing-by-design-impute-the-missing-measurement) — free entry; $500 / $300 / $200 for eligible top three teams; deadline February 28, 2027, 14:59 UTC (23:59 JST).
- [Public dataset (CC BY 4.0)](https://www.kaggle.com/datasets/nozomuk/missing-by-design-unequal-missingness-benchmark)
- [Beginner starter](https://www.kaggle.com/code/nozomuk/missing-by-design-beginner-starter) · [EDA](https://www.kaggle.com/code/nozomuk/missing-by-design-eda-whose-data-are-missing) · [Seven imputation baselines](https://www.kaggle.com/code/nozomuk/missing-by-design-seven-imputation-baselines)

See the competition rules for eligibility and payout details. No competition medals or ranking points are awarded.

## Benchmark at a glance

The 24,000 training rows contain 11.94% group-1 examples. Target missingness is 20.13% in group 0 and 79.86% in group 1; some covariates also have missing values. An independent public validation set contains 12,000 rows and 3,242 masked validation targets. The 8,000 competition test rows are group-balanced; their targets are not public.

Balanced RMSE = sqrt((MSE_group0 + MSE_group1) / 2). Lower is better. Do not use IDs as features. The simulation groups are arbitrary labels, not actual demographic groups.

## Reproduce the public validation experiment

1. Download the public Kaggle dataset above. Extract `train.csv`, `validation.csv`, and `validation_truth.csv` next to `benchmark.py`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Run `python benchmark.py`.

| Method | Overall RMSE | Group 1 RMSE | Balanced RMSE |
|---|---:|---:|---:|
| Global mean | 3.188 | 4.835 | 3.672 |
| Global median | 3.197 | 4.846 | 3.682 |
| Group median | 2.576 | 3.542 | 2.850 |
| KNN | 1.512 | 2.194 | 1.709 |
| Iterative Bayesian ridge | 1.700 | 2.593 | 1.963 |
| Gradient boosting | 1.033 | 1.455 | 1.154 |
| Group-specific boosting | 1.015 | 1.390 | 1.121 |

Reference results are from one synthetic validation sample, not the hidden competition leaderboard. No real-world fairness or causal conclusion follows. Generation mechanism and private evaluation data are withheld during the competition.

## Citation and license

Nozomu Kubota, *Missing by Design: Unequal Missingness Benchmark* (2026), Kaggle. The public benchmark material is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the original dataset when reusing it.

Feedback and reproducible comparisons are welcome.
