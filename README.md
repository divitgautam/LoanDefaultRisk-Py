# LoanDefaultRisk-Py: A Credit Default Model That Was Withheld

A credit-card default model built in Python on six months of payment history for 30,000 clients (Taiwan, 2005), with the
work a lender's model review would expect: reconciled counts, a sealed test set, calibration, a cost-based review
threshold, SHAP explanations and a fairness audit by recorded sex, age and marital status.
The question it answers: **does a score built on card history find next-month defaults at a lower simulated review cost
than flagging everyone or no one, and is it fair enough to recommend?**

![Approach](docs/approach.png)

> **Read this first.** This is an offline demonstration. No lending decision is modelled: a positive prediction means
> "flag for review". Costs are illustrative (5 units per missed default, 1 per false flag; 2:1 and 10:1 also shown). The
> data are one 2005 cohort, so nothing here measures how the model would hold up today. Sex, age and marital status are
> never model features; they are used only to audit fairness.

## Outcome: withheld

The calibrated logistic model beats both simple rules on the sealed test set, but it failed the fairness gate that runs
on out-of-fold predictions before the test set is opened. The withhold rule was written and approved before any model
was trained, and the plan allows no second attempt at the gate.

| Check (withhold rule) | Result | Pass |
|---|---|---|
| Test cost below flag-everyone, interval of the difference below 0 | 0.570 vs 0.779 (difference CI −0.2424 to −0.1762) | yes |
| Test cost below flag-no-one | 0.570 vs 1.106 | yes |
| No open leakage flag | strongest single feature ROC-AUC 0.691; 0 flags | yes |
| Test calibration gap at most 3 pp | 1.8 pp | yes |
| No TPR or FPR gap above 10 pp with an interval excluding 0 (test) | largest 8.5 pp | yes |
| Same gate on out-of-fold predictions (pre-seal) | marital status FPR, "others" vs married, 10.9 pp (CI 3.91 to 17.69) | **no** |

## The brief, answered

Test set: 6,000 clients, read once after the model, threshold and calibrator were fixed. 95% intervals from 2,000
bootstrap resamples of duplicate-profile clusters; Holm correction across the ten tests in Q1, Q3 and Q5.

| Question | Answer |
|---|---|
| 1. How much does XGBoost improve ranking over logistic regression? | A little: test ROC-AUC 0.784 vs 0.771 (+0.0136, CI 0.0083 to 0.0189). Its cost at 5:1 is not clearly lower (−0.0162, CI −0.0351 to 0.0022), so logistic regression was kept by the pre-set rule |
| 2. Which risk ranges show the largest calibration errors? | Mean gap 1.8 pp; 2 of 10 bins miss their interval (0.5 expected by chance), one beside the 0.145 threshold (predicted 15%, observed 18.3%) |
| 3. How do review volume and missed defaults change with the cost ratio? | From 2:1 to 10:1, missed defaults fall from 112 to 13 per 1,000 while flags rise from 197 to 786; the model beats both baselines at every ratio |
| 4. Which repayment features drive the explanations? | September repayment status leads; repayment status carries 43% of all SHAP attribution. Two months late in September adds +1.71 log-odds |
| 5. At the same threshold, which groups face more false flags or missed defaults? | On test, under-30s are falsely flagged 7.13 pp more than 30–44s (significant, under the limit); sex gaps are unclear. Out of fold, "others" vs married FPR 10.9 pp: the reason for withholding |

## Key findings

![Key insights](docs/key_insights.png)

- **Repayment status is the signal.** Clients two or more months late in September default 70% of the time, against 13%
  to 17% for on-time codes.
- **The model is well calibrated, and cheaper than both rules.** Test ROC-AUC 0.771 (CI 0.7554 to 0.7855), Brier 0.137,
  review cost 0.570 per client at 5:1.
- **The cost ratio sets the workload, not the model.** It moves flags from 197 to 786 per 1,000 clients.
- **The fairness failure rests on a small group.** "Others" has 257 development rows; confirming or clearing the gap
  needs about 52,773 scored clients from a later cohort.
- **Protected attributes leak in through other features.** A model on the 26 features predicts marital status with
  ROC-AUC 0.69 and age band with 0.65 (sex 0.55).

## Analysis

| Notebook | Contents |
|---|---|
| `00_load_clean` | Loads the clean table and asserts it against the reconciled reference counts |
| `01_audit` | Hard rules, flags (undocumented codes, duplicates, conflicting labels), leakage timing check |
| `02_eda` | Default rate by repayment status, utilisation and limit by outcome, bill correlation, base rates by group |
| `03_models` | Calibration, threshold, model choice, pre-seal gate, the one test read |
| `04_explain` | Exact linear SHAP: importance, beeswarm, dependence, three fictional profiles |
| `05_fairness` | Rates by group with cluster-bootstrap intervals; proxy check |
| `06_review` | The five questions with Holm-corrected tests; calibration and cost-ratio charts; sample sizes |

The full review is in [docs/data_science_review.md](docs/data_science_review.md); all 19 charts with one finding each are in
[docs/analysis_gallery.md](docs/analysis_gallery.md). Numbers in this README, the review and the gallery are checked against
`results/metrics.json` by `_build/check_facts.py`.

## How it was built

1. **Plan and review.** [docs/PLAN.md](docs/PLAN.md), reviewed before any code with a structured multi-reviewer pass;
   decisions in [docs/review/egm_PLAN.md](docs/review/egm_PLAN.md).
2. **Prepare and reconcile.** `_build/prepare.py` checks the download hash, renames columns and assigns duplicate-profile
   groups and a grouped 80/20 split; `_build/reconcile.py` counts everything twice (raw spreadsheet cells and pandas) and
   writes [docs/reconciliation.md](docs/reconciliation.md).
3. **Train.** `_build/train.py`: nested, grouped cross-validation on the development rows only, logistic regression and
   XGBoost, giving out-of-fold scores and one final model per family.
4. **Analyse.** Seven notebooks generated from cell files in `analysis/_cells/` and executed by `analysis/_make_notebooks.py`.

## Reproduce

Python 3.13 on Windows. The data are not in this repository: download the zip named in [data/SOURCE.md](data/SOURCE.md)
and unpack it into `data/raw/uci350/`.

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name loandefaultrisk
.venv\Scripts\python -I _build\prepare.py
.venv\Scripts\python -I _build\reconcile.py
.venv\Scripts\python -I _build\kickoff_gate.py
.venv\Scripts\python -I _build\train.py
cd analysis
..\.venv\Scripts\python _make_notebooks.py
cd ..
.venv\Scripts\python -I _build\check_facts.py
```

## Limits and what is not claimed

- Not claimed: causality, performance on rejected applicants, present-day suitability, fairness certification, legal
  compliance, or any real credit decision.
- One cohort: a random hold-out does not measure stability over time.
- Undocumented codes (PAY −2 and 0, EDUCATION 0/5/6, MARRIAGE 0) are kept as their own categories, not recoded.
- Excluding protected attributes does not remove their information from the other features (see the proxy check).
- SHAP describes the model, not causes.

## Data, licence and credits

- **Data:** Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C55S3H. Licence: CC BY 4.0 (`data/LICENSE_source.txt`).
- **Changes made to the data:** columns renamed, the two-row header flattened, undocumented codes kept as categories,
  utilisation added (bill ÷ limit), duplicate-profile groups and a split column added. Raw rows are not published; only
  aggregates and fictional examples appear here.
- **Code:** written by Divit Gautam with Claude; plan brief and dataset shortlist by ChatGPT.
