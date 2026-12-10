# Analysis gallery

19 charts from the notebooks in `analysis/` (regenerate with `python analysis/_make_notebooks.py`). Style: brand blue and
gold for categories, ColorBrewer YlGnBu for magnitudes, RdBu for the SHAP beeswarm; action titles, source footnotes and
95% intervals on inferential charts. Every number below is checked by `_build/check_facts.py`.

## Audit (`docs/audit/`, notebook 01)

| Chart | Finding |
|---|---|
| ![](audit/01_flags.png) `01_flags` | PAY_SEP 0 (14,737 rows) and −2 (2,759) are undocumented; 833 rows sit in 170 duplicate-profile groups, 680 of them with conflicting labels. All kept, none recoded. |
| ![](audit/02_leakage_auc.png) `02_leakage_auc` | No single feature leaks the outcome: the strongest, PAY_SEP, reaches ROC-AUC 0.691 on development rows. |

## Exploratory analysis (`docs/eda/`, notebook 02, development rows only)

| Chart | Finding |
|---|---|
| ![](eda/01_default_by_pay_sep.png) `01_default_by_pay_sep` | Two or more months late in September: 70% default; on-time codes 13% to 17%; one month late 34%. |
| ![](eda/02_utilisation_by_outcome.png) `02_utilisation_by_outcome` | Median September utilisation 50% for defaulters vs 27%; 7% of clients are over their limit. |
| ![](eda/03_limit_by_outcome.png) `03_limit_by_outcome` | Defaulters hold lower limits: median NT$ 90,000 vs 150,000. |
| ![](eda/04_bill_correlation.png) `04_bill_correlation` | The six bill months correlate at r ≥ 0.80 (neighbours up to 0.95): read bill coefficients together, not one by one. |
| ![](eda/05_default_by_group.png) `05_default_by_group` | Base rates differ before any model: men 24.1% vs women 20.8% (descriptive; not model features). |

## Models and decision (`docs/ds/`, notebooks 03 and 06)

| Chart | Finding |
|---|---|
| ![](ds/01_oof_cost_by_threshold.png) `01_oof_cost_by_threshold` | At 5:1 the logistic threshold 0.145 costs 0.549 per client out of fold vs 0.779 for flagging everyone. |
| ![](ds/02_oof_calibration.png) `02_oof_calibration` | Out of fold the calibrated logistic model is off by 1.2 pp on average (limit 3 pp). |
| ![](ds/03_test_cost.png) `03_test_cost` | Sealed test: 0.570 per client vs 0.779 and 1.106 for the baselines, yet withheld because the pre-seal fairness gate failed. |
| ![](ds/04_test_calibration.png) `04_test_calibration` | Test calibration gap 1.8 pp; 2 of 10 bins miss their interval, one beside the threshold. |
| ![](ds/05_cost_ratio.png) `05_cost_ratio` | From 2:1 to 10:1, missed defaults fall from 112 to 13 per 1,000 while flags rise from 197 to 786. |

## Explanations (`docs/explain/`, notebook 04)

| Chart | Finding |
|---|---|
| ![](explain/01_importance.png) `01_importance` | September repayment status leads (0.49 log-odds); repayment status carries 43% of all attribution. |
| ![](explain/02_beeswarm.png) `02_beeswarm` | Late payment pushes risk up sharply; large recent payments pull it down. |
| ![](explain/03_dependence.png) `03_dependence` | Two months late in September adds +1.71 log-odds; utilisation's own column adds +0.18 per 100% used. |
| ![](explain/04_fictional_profiles.png) `04_fictional_profiles` | Three fictional clients score 6%, 11% and 78% against the 0.145 threshold. |

## Fairness (`docs/fairness/`, notebook 05)

| Chart | Finding |
|---|---|
| ![](fairness/01_rates_by_group_test.png) `01_rates_by_group_test` | On test no TPR or FPR gap reaches 10 pp; the largest is 8.5 pp (age). |
| ![](fairness/02_gaps.png) `02_gaps` | The one rule failure: out of fold, "others" are falsely flagged 10.9 pp more often than married clients. |
| ![](fairness/03_proxy_auc.png) `03_proxy_auc` | The model features predict marital status (AUC 0.69) and age band (0.65) better than sex (0.55). |
