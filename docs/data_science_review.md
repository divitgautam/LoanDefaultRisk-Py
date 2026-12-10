# Data science review: LoanDefaultRisk-Py

Numbers come from `results/metrics.json` (written by the notebooks in `analysis/`) and dataset counts from
`data/clean/reference.json`; `_build/check_facts.py` checks every number in this file against them.
Data: UCI 350, "Default of credit card clients" (Yeh 2009, CC BY 4.0), one Taiwanese cohort from 2005. Offline
demonstration only: no lending decision is modelled, and cost units are illustrative.

**Outcome: the demo recommendation is withheld.** The model beats both simple rules on the sealed test set, but the
fairness gate that runs on out-of-fold predictions before the test set is opened failed on marital status. The plan
treats that as final (no mitigation loop).

## 0. Read this first: what the data and the process look like

| Check | Result | What it means |
|---|---|---|
| Two independent count paths (R1) | xlrd cell reads and pandas agree exactly; all 8 shortlist counts match | The dataset is the one the brief describes |
| Undocumented codes | EDUCATION 0/5/6 on 345 rows, MARRIAGE 0 on 54, PAY_SEP −2 on 2,759 and 0 on 14,737 | Kept as their own categories, never recoded (`docs/audit.md`) |
| Duplicate profiles | Identical feature rows are grouped and never split across development and test | Every interval uses a bootstrap over these clusters |
| Leakage timing check | Strongest single feature PAY_SEP, ROC-AUC 0.691; 0 open flags | No feature records the outcome month |
| Kickoff gate | Logistic baseline ROC-AUC 0.7829 on a development hold-out | Signal is real before any tuning |
| Base rate | 22.1% of clients default next month | Flag-all cost 0.779, flag-none cost 1.106 at 5:1 |

## 1. Questions, methods, results

Test set: 6,000 clients, read once after the model, threshold and calibrator were fixed. Intervals: 95% bootstrap over
duplicate-profile clusters (2,000 resamples, paired across models). Holm correction across the ten tests in Q1, Q3 and Q5;
"no clear difference" only where the interval includes 0.

**Q1. How much does XGBoost improve ranking over logistic regression?** Method: nested grouped cross-validation on the
24,000 development rows, then the test set; paired cluster bootstrap. Result: XGBoost ranks a little better, ROC-AUC
0.784 vs 0.771 on test (difference +0.0136, CI 0.0083 to 0.0189, Holm p = 0.005; out of fold +0.00645, CI 0.00354 to
0.00935). Its review cost at 5:1 is not clearly lower: −0.0162 per client on test (CI −0.0351 to 0.0022, Holm p = 0.435),
−0.00658 out of fold (CI −0.01596 to 0.00286). So what: by the pre-set rule (lower cost with a CI below 0 and a Brier within
0.005) logistic regression was kept. The ranking gain is real but does not turn into a clear cost saving.

**Q2. Which risk ranges show the largest calibration errors?** Method: 10 equal-frequency bins of 600 test clients, Wilson
intervals per bin. Result: mean gap 1.8 pp (limit 3 pp). 2 of 10 bins miss their interval, against 0.5 expected by chance:
the 9% bin is over-predicted (observed 5.5%, gap 3.1 pp) and the 15% bin under-predicted (observed 18.3%). So what: the
second bin sits next to the 0.145 threshold, so probabilities there deserve least trust; recalibrate on a newer cohort
before any use.

**Q3. How do review volume and missed defaults change with the cost ratio?** Method: the threshold is re-chosen out of fold
for each ratio and applied to the test set. Result: see the table. Going from 5:1 to 10:1 misses 37.5 fewer defaults per
1,000 clients (CI −42.29 to −32.73, Holm p = 0.005); going to 2:1 misses 61.7 more (CI 54.94 to 68.69, Holm p = 0.005).
The model beats both baselines at every ratio. So what: the ratio, not the model, decides the review workload; it needs
a real cost estimate before any threshold is chosen.

| Cost ratio | Threshold | Flagged per 1,000 (CI) | Missed defaults per 1,000 (CI) | Cost (CI) | Flag-all | Flag-none |
|---|---|---|---|---|---|---|
| 2:1 | 0.305 | 197 (186 to 209) | 112 (104 to 121) | 0.3125 (0.2952 to 0.33) | 0.7788 | 0.4423 |
| 5:1 | 0.145 | 488 (474 to 501) | 50.5 (45 to 56) | 0.5697 (0.5419 to 0.5982) | 0.7788 | 1.1058 |
| 10:1 | 0.095 | 786 (776 to 796) | 13 (10 to 16) | 0.7083 (0.6796 to 0.7383) | 0.7788 | 2.2117 |

**Q4. Which repayment features drive the model's explanations?** (descriptive) Method: exact linear SHAP on the log-odds,
one-hot columns summed to the 26 source features. Result: September repayment status leads (mean |SHAP| 0.49 log-odds);
the six repayment-status features carry 43% of all attribution. Two months late in September adds +1.71 log-odds against
the average client; large recent payments pull risk down. Three fictional profiles score 6%, 11% and 78%. So what: the
model mostly reads recent repayment behaviour; SHAP describes the model, not causes.

**Q5. At the same threshold, which groups face more false flags or missed defaults?** Method: true- and false-positive
rates by recorded sex, age band and marital status at t = 0.145; gap between the highest and lowest non-sparse group.
Result on test: no gap reaches the 10 pp limit. Under-30s are falsely flagged more often than 30–44s (+7.13 pp, CI 3.9
to 10.18, Holm p = 0.005); their TPR gap against 45–59 (+8.5 pp, CI 1.86 to 15.06) loses significance after Holm (p =
0.09). Sex gaps are small and unclear (FPR +2.13 pp, CI −0.79 to 5.16; TPR +0.72 pp, CI −3.95 to 5.25). Out of fold,
clients with marital status "others" were falsely flagged 10.9 pp more often than married clients (CI 3.91 to 17.69):
the only rule failure, and the reason for withholding. So what: age gaps are real but under the limit; the marital
failure rests on 257 development rows and needs a larger sample to confirm or clear.

## 2. What the nulls mean

- **Cost, XGBoost vs logistic:** the test interval runs from a saving of 0.0351 to an extra 0.0022 per client. Savings
  of that size cannot be ruled out; the data could not show one clearly.
- **Sex gaps:** intervals of about ±5 pp around small estimates. Gaps of a few points either way remain possible, but a
  10 pp gap is unlikely.
- **Marital TPR and FPR on test:** the test pair is single vs married (both large); "others" (66 test rows) and "unknown"
  (12) are sparse there, so the test set cannot check the out-of-fold failure.

## 3. Recommendations, framed as tests

Nothing here is a lending recommendation. Sample sizes: two-sided alpha 0.05, power 0.8, equal arms, arcsine method.

| # | Test | Why | Size |
|---|---|---|---|
| 1 | Shadow-score a later cohort without acting on the scores; re-check the marital FPR gap and calibration | The only failure rests on a small group; a random hold-out cannot show drift | 387 non-defaulting "others" clients per comparison, about 52,773 scored clients at today's mix |
| 2 | Estimate real costs of a missed default and a review before choosing a ratio | Q3: the ratio moves the workload from 197 to 786 flags per 1,000 | Finance input, no sample |
| 3 | Only after 1 and 2 pass: randomised review pilot at the chosen threshold, flagged clients reviewed vs not | Whether review lowers default among flagged clients is unknown | 1,376 flagged clients per arm to detect a 5 pp drop from 35% |

**Considered and rejected:** reject inference (no data on declined applicants), causal claims (observational data),
chronological validation (one cohort, no dates), protected attributes as features, and training-time fairness constraints
(the plan withholds instead of tuning until the gate passes).

## 4. Data we would need

1. A later cohort with the same fields, to test stability and the marital gap.
2. Real costs of a missed default and of a manual review.
3. Definitions for PAY codes −2 and 0 and EDUCATION 0/5/6 from the data owner.
4. Outcomes of review actions, to measure whether review changes anything.

## 5. Reproduce

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -I _build\prepare.py
.venv\Scripts\python -I _build\reconcile.py
.venv\Scripts\python -I _build\kickoff_gate.py
.venv\Scripts\python -I _build\train.py            # about 10 minutes; writes models/ (not committed)
cd analysis; ..\.venv\Scripts\python _make_notebooks.py
..\.venv\Scripts\python -I ..\_build\check_facts.py
```

Charts: `docs/analysis_gallery.md`.
