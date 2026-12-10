# PLAN: LoanDefaultRisk-Py (portfolio P08)

- **Dataset:** shortlist #1, UCI "Default of Credit Card Clients" (record 350, CC BY 4.0, Yeh 2009, DOI 10.24432/C55S3H).
  **Not approved or downloaded yet:** Divit approves the pick and the download of the UCI ZIP into `data/raw/`.
- **Inputs:** `docs/brief.md` (decision, cost ratio, metric contract, five questions, limits, hook), `docs/dataset_shortlist.md`
  (counts to reconcile, audit risks) and `docs/kickoff.md`.
- **Standard:** `D:\Wolf\PBI\powerbi-modelling-mcp\docs\ANALYSIS.md` (complete analysis) and GATES.md "Analysis-only project".
  Kit: notebook builder and chart style from `D:\Wolf\PBI\MarketingROI-PBI\analysis` and `powerbi-modelling-mcp\toolkit\viz_style.py`.

## 0. Decision and success
- **Decision (offline demonstration only):** pick one review threshold for a default-risk score, or withhold the model.
  A positive prediction means "flag for review"; no lending decision is modelled.
- **Success:**
  - The logistic baseline passes the kickoff gate (out-of-fold ROC-AUC > 0.70 on development data).
  - The chosen model and threshold beat both flag-all and flag-none on the sealed test set at the 5:1 cost ratio.
  - Every number in the README and the review comes from `results/metrics.json`, and R1 reconciliation passes.
  - Q1–Q5 of the brief are answered with 95% bootstrap intervals, or with "no clear difference".
  - Protected attributes (sex, age, marital status), their derivatives and ID are never model features.

## 1. Scope facts (from the shortlist; reconciled in Phase 2)
- 30,000 clients; label "default payment next month" = 1 for 6,636 (22.12%). Taiwan, history April–September 2005; outcome October 2005.
- Columns: ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2–PAY_6 (PAY_0 = September, PAY_2 = August; there is
  no PAY_1), BILL_AMT1–6, PAY_AMT1–6 (1 = September … 6 = April), target. The XLS has two header rows.
- Undocumented codes: EDUCATION 0/5/6 (14/280/51 rows), MARRIAGE 0 (54), PAY_* −2 and 0 (PAY_0: 2,759 and 14,737).
- One cohort and one outcome window: no chronological holdout is possible; the test set is a random stratified hold-out.

## 2. Phase 0: setup
- `py -3.13 -m venv .venv`; `requirements.txt`: pandas, numpy, scipy, scikit-learn, xgboost, shap, fairlearn, statsmodels,
  matplotlib, seaborn, openpyxl, xlrd (the source is `.xls`), nbformat, nbclient, ipykernel, jinja2, pypdfium2.
  Pin the versions that install; add a dated line to `D:\Wolf\PBI\_knowledge\tools_and_trends.md`.
- Copy the analysis kit (`_setup.py`, `_make_notebooks.py`, `config.json` pattern) and `viz_style.py`; copy `guide_kit.py` for Phase 9.
- `data/SOURCE.md`: URL, download date, ZIP and XLS SHA-256, citation, licence; licence text saved as `data/LICENSE_source.txt`.

## 3. Phase 1: audit (`_build/audit.py` → `docs/audit.md`, `docs/audit/*.png`)
- **Must hold (asserted):** 30,000 rows; ID unique; target in {0, 1}; no nulls; LIMIT_BAL > 0; AGE 21–79 (or the observed range, stated).
- **Flags (counted, each with a decision):** undocumented EDUCATION/MARRIAGE/PAY codes (kept as their own category, never
  merged silently); negative BILL_AMT (kept, signed transform); PAY_AMT > previous bill; exact duplicate profiles
  (all columns except ID and target; grouped in every split); duplicate profiles with conflicting labels (counted).
- **Leakage review:** a timing table, one row per column, with the month it describes; every feature ends by September 2005.
  Single-feature ROC-AUC per column on development data; any value above 0.85 stops the build until explained.

## 4. Phase 2: reconciliation, R1 (`_build/prepare.py`, `_build/reconcile.py` → `docs/reconciliation.md`)
- `prepare.py` is the only writer of `data/clean/credit.csv` (renamed columns, PAY_0 → PAY_SEP etc., raw codes kept, `dup_group` id).
- `reconcile.py` computes every reference number two independent ways (pandas groupby vs numpy on the raw XLS) and asserts
  equality: row count, default count and rate, the code counts in §1, group sizes and default rates by sex, age band and marital status.
  Writes `data/clean/reference.json`; mismatches against the shortlist are reported, not overwritten.
- **Metric functions** (`analysis/metrics.py`): own implementations of ROC-AUC (rank with ties), average precision, Brier,
  equal-frequency calibration gap, cost, selection/TPR/FPR, each asserted equal to scikit-learn or Fairlearn to 1e-9.

## 5. Phase 3: EDA (notebooks 00–02)
- `00_load_clean` (asserts, reference check), `01_audit` (flags and timing), `02_eda`: default rate by PAY_SEP status with
  Wilson CIs, utilisation (BILL ÷ LIMIT) and payment ratio distributions by outcome, limit by outcome, correlation of the six
  bill months, default rate by each protected group (descriptive only).

## 6. Phase 4: models (`03_models`)
- **Split:** 20% sealed test set with `StratifiedGroupKFold` (groups = `dup_group`, seed 42); development = the other 80%.
  The test set is read once, after model and threshold are fixed (asserted by a flag file written at that moment).
- **Features:** LIMIT_BAL, EDUCATION, PAY_SEP…PAY_APR, BILL_AMT1–6, PAY_AMT1–6, plus utilisation and payment ratio per month.
  Excluded: ID, SEX, AGE, MARRIAGE and anything derived from them. EDUCATION and LIMIT_BAL are proxy-checked (§8).
- **Logistic regression:** one-hot PAY statuses (values ≥ 3 pooled) and EDUCATION; signed log1p + standardise amounts;
  L2, C chosen from 7 values by inner CV on log loss. All preprocessing inside a `Pipeline`.
- **XGBoost:** raw features; 20-configuration random search (depth, learning rate, n_estimators with early stopping on an
  inner split, min_child_weight, subsample), log loss, seed 42.
- **Calibration:** for each model compare raw, sigmoid and isotonic (`CalibratedClassifierCV`, cv=5, inside the training
  folds); keep the lowest out-of-fold Brier.
- **Out-of-fold predictions:** 5-fold `StratifiedGroupKFold` on development data, the same folds for both models.
- **Threshold:** grid 0.005–0.995 step 0.005 minimising (5 × FN + FP) / N on OOF predictions, ties to fewer flags; start
  point 1/6. Repeat at 2:1 and 10:1. Flag-all cost = share of non-defaults; flag-none cost = 5 × default rate.
- **Model choice:** logistic regression, unless XGBoost lowers OOF cost with a paired bootstrap 95% CI of the cost
  difference below 0 **and** its OOF Brier is within 0.005 of the logistic Brier.
- **Test report:** ROC-AUC, average precision vs prevalence, Brier, 10-bin calibration table with counts and weighted gap,
  cost at the chosen threshold vs flag-all and flag-none; 2,000 paired bootstrap resamples (both models on the same rows).
- **Withhold rule (from the brief):** no demo recommendation if test cost does not beat both baselines, if any leakage
  flag is open, if the calibration gap exceeds 3 pp, or if a fairness gap fails §8.

## 7. Phase 5: explanations (`04_explain`)
- SHAP for the chosen model: TreeExplainer on the XGBoost margin, or LinearExplainer on the logistic log-odds (explanations
  are of the uncalibrated score; calibration is monotone and stated). Fallback if shap and xgboost versions clash:
  `Booster.predict(pred_contribs=True)`, which returns the same TreeSHAP values.
- Global: mean |SHAP| bar, beeswarm, dependence plots for PAY_SEP and utilisation.
- Case level: three **fictional** profiles built from medians and typical PAY patterns (low, near-threshold, high risk);
  no real row is shown. SHAP describes the model, not causes (stated on every chart).

## 8. Phase 6: fairness (`05_fairness`)
- Fairlearn `MetricFrame` on the test set at the chosen threshold: count, selection rate, TPR, FPR, and calibration gap by
  sex, age band (< 30, 30–44, 45–59, 60+) and marital status (unknown code kept as its own group), each separately.
- 95% bootstrap intervals (2,000 resamples) for each rate and each gap (highest minus lowest group, pp). Groups with fewer than
  100 rows or 20 defaults are marked sparse and not interpreted.
- **Proxy check:** how well the features predict each protected attribute (ROC-AUC); a model without EDUCATION and
  LIMIT_BAL as a sensitivity run.
- **Disparity rule:** a TPR or FPR gap above 10 pp whose 95% interval excludes 0 counts as unresolved and triggers the
  withhold rule. A Fairlearn `ThresholdOptimizer` run may be shown as an exploration only (it needs the protected
  attribute at decision time) and is never the shipped model.

## 9. Phase 7: data science review (`docs/data_science_review.md`)
- Q1–Q5 of the brief, each as Question → Method → Result (estimate, 95% CI) → So what; nulls stated; multiple-comparisons note.
- Cost-ratio sensitivity table (2:1, 5:1, 10:1): threshold, flags per 1,000 clients, missed defaults per 1,000, cost.
- Considered and rejected: reject inference, causal claims, chronological validation (one cohort), using protected attributes as features.
- Chart gallery in `docs/ds/`, playbook colours, action titles; every chart headline asserted against `results/metrics.json`.

## 10. Phase 8: publish
- README (results table = facts_source, citation, CC BY 4.0, description of changes, limits), `docs/linkedin_post.md`
  drafted here and posted through TheDataWolf, `docs/LoanDefaultRisk-Py_Project_Guide.pdf` via `_build/make_project_guide.py`,
  five-line retro into the toolkit's LESSONS.md. GitHub repo private until Divit approves public.

## 11. Risks and not claimed
- **Not claimed:** causality, performance on rejected applicants, present-day suitability, fairness certification, legal
  compliance, real credit decisions. The 5:1 cost ratio is illustrative (also 2:1 and 10:1).
- **Undocumented codes** may hide data errors: kept separate and reported, never recoded to look clean.
- **One cohort:** a random hold-out overstates stability over time; stated next to every test metric.
- **Proxy effects:** excluding protected attributes does not remove them from LIMIT_BAL or EDUCATION; §8 measures it.
- **Privacy:** raw rows stay local; only aggregates and fictional worked examples are published.

## 12. Roles, gates, files
- Claude builds; ChatGPT wrote the brief and shortlist; Antigravity reruns the notebooks from scratch as QA; Divit approves
  the dataset download, publishing and the repo going public.
- EGM review of this plan before building (`docs/review/egm_PLAN.md`); no unslop (not a web UI).
- Notebooks: `00_load_clean`, `01_audit`, `02_eda`, `03_models`, `04_explain`, `05_fairness`, built from `analysis/_cells/`.
