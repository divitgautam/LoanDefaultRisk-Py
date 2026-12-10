# PLAN: LoanDefaultRisk-Py (portfolio P08)

Revised 2026-12-11 after the EGM review (decisions in `docs/review/egm_PLAN.md`). Section N describes Phase N.

## Sources and standards
- **Dataset:** shortlist #1, UCI "Default of Credit Card Clients" ([record 350](https://archive.ics.uci.edu/dataset/350),
  CC BY 4.0, Yeh 2009, DOI 10.24432/C55S3H). Approved by Divit and downloaded 2026-12-11 into `data/raw/`; hashes and
  citation in `data/SOURCE.md`, licence in `data/LICENSE_source.txt`.
  Rejected: #2 OpenML 43454 (no observation dates or outcome horizon; an age of 144); #3 South German Credit (bad loans
  heavily oversampled, loan-term outcome instead of next month, 1,000 rows).
- **Inputs:** `docs/brief.md` (decision, cost ratio, scorecard definitions, five questions, limits, LinkedIn hook),
  `docs/dataset_shortlist.md` (counts to reconcile, audit risks), `docs/kickoff.md` (deliverables, first test, gates).
- **Standards:** `D:\Wolf\PBI\powerbi-modelling-mcp\docs\ANALYSIS.md` (complete analysis: audit, EDA, reconciliation,
  data science review, notebooks, chart gallery) and `D:\Wolf\Wolf-Agent-System\GATES.md` "Analysis-only project".
- **Kit:** the generic template `D:\Wolf\PBI\powerbi-modelling-mcp\template\analysis` (as ANALYSIS.md says), plus
  `viz_style.py` and `colorbrewer.py` from `D:\Wolf\PBI\powerbi-modelling-mcp\toolkit`.

## Decision and success
- **Problem:** the brief's credit-risk lead asks whether a score built on six months of card history identifies next-month
  defaults at a lower simulated review cost than flagging everyone or no one.
- **Decision (offline demonstration only):** pick one review threshold, or withhold the demo recommendation. A positive
  prediction means "flag for review"; no lending decision is modelled. Withholding with evidence is a valid outcome.
- **Cost:** 5 units per missed default (FN), 1 per false flag (FP); cost = (5 × FN + FP) / N. Illustrative; also 2:1 and 10:1.
- **Project success:**
  - The kickoff gate passes (Phase 1), or a miss is investigated and handled as Phase 1 says.
  - Every result number in the README and `docs/data_science_review.md` comes from `results/metrics.json`; dataset counts
    come from `data/clean/reference.json`; reconciliation R1 (two independent count paths, Phase 3) passes.
  - Q1–Q5 of the brief are answered with a 95% interval wherever one exists; "no clear difference" is said only when the
    interval of a difference includes 0. Q4 is descriptive.
  - Sex, age, marital status, anything derived from them, and ID are never model features.
- **Demo recommendation:** made only if the withhold rule (Phase 5) passes. Limits and things not claimed: §11.
- **Out of scope:** the kickoff's optional one-page Power BI or HTML risk view (Divit, 2026-12-11).

## Scope figures (from the shortlist; to be reconciled in R1)
- 30,000 clients; target "default payment next month" (renamed `default`) = 1 for 6,636 (22.12%). Taiwan; history
  April–September 2005; outcome month inferred as October 2005 from the next-month label.
- Columns: ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0 and PAY_2 to PAY_6 (PAY_0 = September, PAY_2 = August; there
  is no PAY_1), BILL_AMT1 to 6 and PAY_AMT1 to 6 (1 = September … 6 = April, per the UCI variable notes), target. The XLS
  has two header rows. A September payment may settle the August bill.
- PAY status: −1 = paid duly, 1 to 9 = months of delay; −2 and 0 are undocumented and kept as their own categories.
- Undocumented codes: EDUCATION 0, 5 and 6 (14, 280 and 51 rows); MARRIAGE 0 (54 rows); PAY_0 −2 and 0 (2,759 and
  14,737 rows). Counts for PAY_2 to PAY_6 come from the audit.
- One cohort and one outcome window: no chronological hold-out is possible. The test set is a stratified hold-out with
  duplicate profiles grouped.

## 0. Phase 0: setup
- `py -3.13 -m venv .venv`. `requirements.txt` (each with its use): pandas, numpy, scipy (intervals), scikit-learn (models,
  metrics, splits), xgboost, shap, fairlearn (MetricFrame), xlrd (reads the `.xls`), matplotlib and seaborn (kit charts),
  nbformat, nbclient, ipykernel (notebook builder). Guide-only packages are added in Phase 9. Pin the versions that install;
  add a dated line (date, package versions, anything notable) to `D:\Wolf\PBI\_knowledge\tools_and_trends.md`.
  If shap or xgboost has no Python 3.13 wheel, use 3.12 and say so.
- Copy the template kit into `analysis/`; rewrite `data_io.py` to load `data/clean/credit.csv` (no date column) and
  `reference.json`; set `config.json` keys (project name, brand and accent colours, sequential scheme, `pii: ["ID"]`);
  edit `BOOKS` in `_make_notebooks.py` to the seven notebooks in §12. Copy `viz_style.py` and `colorbrewer.py` into `_build/`.
- Verify the ZIP and XLS SHA-256 against `data/SOURCE.md`.
- Exit check: `python analysis/_make_notebooks.py` builds and runs an empty `00_load_clean`.

## 1. Phase 1: prepare and kickoff gate
- `_build/prepare.py` is the only writer of `data/clean/credit.csv`. It reads the XLS, renames columns (PAY_0, PAY_2…PAY_6 →
  PAY_SEP…PAY_APR; BILL_AMT1…6 → BILL_SEP…BILL_APR; PAY_AMT1…6 → PAYAMT_SEP…PAYAMT_APR; target → `default`), keeps raw codes,
  and adds:
  - `dup_group`: an id shared by rows with identical model-feature values (§5 feature list); singletons get their own id.
  - `split`: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `default` with groups `dup_group`;
    fold 0 = `test` (about 20%), the rest = `dev`.
- **Kickoff gate:** a logistic baseline (the §5 logistic pipeline, C = 1) on a grouped 20% hold-out of `dev` reaches
  ROC-AUC > 0.70. On a miss: investigate (codes, leakage, split); if the cause is not found, stop and propose shortlist #2
  with the question and horizon revised, for Divit to approve.

## 2. Phase 2: audit (cell `01_audit` → `docs/audit.md`, `docs/audit/*.png`)
- **Asserted:** 30,000 rows; ID unique; `default` in {0, 1}; no missing values; LIMIT_BAL > 0; AGE within 21–79.
- **Flags, each with a decision:** undocumented EDUCATION, MARRIAGE and PAY codes (kept as their own categories, never merged
  silently); negative bills (kept; signed transform); payment above the previous month's bill (kept; reported as
  overpayment); duplicate profiles (grouped in every split); duplicate profiles with conflicting labels (kept; count reported
  as label noise).
- **Leakage review:** a timing table, one row per column, with the month it describes. Pass if every feature describes
  September 2005 or earlier. Single-feature ROC-AUC on `dev`, direction-adjusted (max(AUC, 1 − AUC)).
  A **leakage flag** is a column dated after September 2005 or with that AUC above 0.85; it is closed when the column is
  dropped or its reason is written in `docs/audit.md`.

## 3. Phase 3: reconciliation, R1 (`_build/reconcile.py` → `docs/reconciliation.md`, `data/clean/reference.json`)
- Two independent paths, as in `D:\Wolf\PBI\MarketingROI-PBI\_build\reconcile.py`: path A reads the XLS with `xlrd` cell
  reads (skipping the two header rows); path B uses pandas on `credit.csv`. Both compute row count, default count and rate,
  the code counts above, and group sizes and default rates by sex, age band and marital status.
- **R1 passes** when both paths agree exactly and match the shortlist counts. A shortlist mismatch is reported and stops the
  build until explained in `docs/reconciliation.md`.
- **Metrics:** library functions (`roc_auc_score`, `average_precision_score`, `brier_score_loss`, Fairlearn `MetricFrame`).
  Own code only in `analysis/metrics.py`: `cost()` and `calib_gap()` (10 equal-frequency bins on rank, count-weighted mean
  absolute gap between mean prediction and default rate), each tested on a hand-built case.
- **Results store:** `analysis/results.py` `record(key, value)` merges keys into `results/metrics.json`.

## 4. Phase 4: EDA (notebooks `00_load_clean`, `01_audit`, `02_eda`)
- `00_load_clean`: loads `credit.csv`, asserts it against `reference.json`.
- `01_audit`: the Phase 2 audit and its charts.
- `02_eda`: default rate by PAY_SEP status with Wilson CIs (`viz_style.wilson()`); utilisation_k = BILL_k ÷ LIMIT_BAL by
  outcome; limit by outcome; correlation of the six bill months; default rate by protected group (descriptive only).

## 5. Phase 5: models (`03_models`)
- **Features:** LIMIT_BAL, EDUCATION, PAY_SEP…PAY_APR, BILL_SEP…BILL_APR, PAYAMT_SEP…PAYAMT_APR, utilisation per month.
  Excluded: ID, SEX, AGE, MARRIAGE and anything derived from them.
- **Folds:** 5-fold `StratifiedGroupKFold` (groups `dup_group`, shuffle, seed 42) on `dev`, the same folds for both models.
  Tuning is nested inside each outer training fold (3 grouped inner folds, log loss).
- **Logistic regression:** one-hot PAY statuses (values ≥ 3 pooled) and EDUCATION (`handle_unknown="ignore"`); amounts
  transformed with sign(x)·log1p(|x|), then standardised; L2, C ∈ {0.001, 0.01, 0.1, 1, 10, 100, 1000}. All in a `Pipeline`.
- **XGBoost:** raw features; 20 random configurations: max_depth 2–6, learning_rate 0.02–0.2 (log scale), min_child_weight
  1–20, subsample 0.6–1.0, colsample_bytree 0.6–1.0; n_estimators by early stopping (50 rounds, cap 2,000) on a grouped
  20% split of the training fold; seed 42.
- **Calibration:** a sigmoid calibrator fitted on each model's out-of-fold scores; isotonic only if the OOF calibration gap
  exceeds 3 pp.
- **Final model:** hyperparameters from one search on all of `dev`; one base model refit on all of `dev`; the calibrator above
  applied to it. This single model is tested and explained.
- **Threshold:** flag when p ≥ t; grid 0.005–0.995, step 0.005, minimising cost on calibrated OOF predictions, ties to fewer
  flags; 1/6 (the brief's starting value for a calibrated score) reported next to the chosen t. Repeated at 2:1 and 10:1.
  Flag-all cost = share of non-defaults (≈ 0.779); flag-none cost = r × default rate (≈ 1.106 at 5:1).
- **Model choice:** logistic regression, unless XGBoost lowers OOF cost (each model at its own OOF-optimal threshold) with the
  bootstrap 95% CI of the difference (XGBoost minus logistic) below 0 **and** its OOF Brier is within 0.005 of the logistic Brier.
- **Bootstrap (everywhere):** 2,000 resamples of `dup_group` clusters, paired across models; thresholds held fixed.
- **Pre-seal gate:** the calibration gap and the §7 disparity rule run on the chosen model's OOF predictions first. A failure is
  reported and leads to withholding (no mitigation loop).
- **Test set:** scored once, after the model and threshold are fixed: ROC-AUC, average precision vs prevalence, Brier, the
  10-bin calibration table with counts and gap, cost vs flag-all and flag-none. Writes `models.*`, `threshold.*`, `test.*`.
- **Withhold rule** (the brief's rule; the 3 pp and 10 pp limits are plan-chosen, approved by Divit 2026-12-11): no demo
  recommendation if the test cost is not below both baselines with the CI of (model − flag-all) below 0, if any leakage flag
  is open, if the test calibration gap exceeds 3 pp, or if the §7 disparity rule fails.

## 6. Phase 6: explanations (`04_explain`)
- SHAP on the final base model (before calibration; the sigmoid calibrator is monotone): TreeExplainer on the XGBoost margin,
  or LinearExplainer on the logistic log-odds with encoded columns summed back to source features. If shap fails on the
  pinned xgboost: `Booster.predict(pred_contribs=True)`.
- Global: mean |SHAP| bar, beeswarm, dependence plots for PAY_SEP and utilisation_SEP.
- Case level: three **fictional** profiles (low, near-threshold, high risk) from medians and the modal PAY pattern of each
  risk band, passed through the pipeline; no real row is shown. "SHAP describes the model, not causes" on every chart.
  Writes `explain.*`.

## 7. Phase 7: fairness (`05_fairness`)
- Fairlearn `MetricFrame` on the test set at the chosen threshold (and on OOF predictions for the pre-seal gate): count,
  selection rate, TPR, FPR and calibration gap by sex, age band (< 30, 30–44, 45–59, 60+) and marital status (unknown code
  kept as its own group), each separately. Undefined rates are shown as "undefined".
- 95% bootstrap intervals for each rate and each gap (highest minus lowest group, pp). Groups with fewer than 100 rows or 20
  defaults are marked sparse, reported, and left out of the gap used by the disparity rule.
- **Proxy check (descriptive only):** a logistic model per protected attribute from the model features; one-vs-rest macro
  ROC-AUC reported. No gate.
- **Disparity rule:** a TPR or FPR gap above 10 pp whose 95% interval excludes 0 fails and triggers the withhold rule.
  Writes `fairness.*`.

## 8. Phase 8: data science review (`docs/data_science_review.md`, from the template)
- The brief's five questions, each as Question → Method → Result (estimate, 95% CI) → So what; null results stated; Holm
  correction across the tests in Q1, Q3 and Q5:
  1. How much does XGBoost improve ranking over logistic regression, if at all?
  2. Which risk ranges show the largest calibration errors? (Wilson intervals per bin)
  3. How do review volume and missed defaults change with the cost ratio?
  4. Which repayment features drive global and anonymous case-level SHAP explanations? (descriptive)
  5. At the same threshold, which groups face more false flags or missed defaults?
- Cost-ratio sensitivity table (2:1, 5:1, 10:1): threshold, flags per 1,000 clients, missed defaults per 1,000, cost.
- Recommendations framed as tests with sample sizes. Considered and rejected: reject inference, causal claims, chronological
  validation (one cohort), protected attributes as features, training-time fairness constraints.
- Chart gallery `docs/analysis_gallery.md` and `docs/ds/` (playbook colours, action titles). `_build/check_facts.py` asserts
  every chart headline and README result number against `results/metrics.json` and `reference.json`.

## 9. Phase 9: publish
- README (results table checked by `check_facts.py`, an "Analysis" section, citation, CC BY 4.0, description of changes,
  limits); `docs/linkedin_post.md` drafted here, posted through TheDataWolf; `docs/LoanDefaultRisk-Py_Project_Guide.pdf`
  via `_build/make_project_guide.py` on `guide_kit.py` (needs headless Edge; add jinja2 and pypdfium2 here); five-line retro
  into `D:\Wolf\PBI\powerbi-modelling-mcp\docs\LESSONS.md`. GitHub repo private until Divit approves public.

## 10. Phase-independent rules
- The test set is scored once, in Phase 5, after the model and threshold are fixed.
- Each phase ends with `python analysis/_make_notebooks.py` running its notebooks without error.

## 11. Risks and not claimed
- **Not claimed:** causality, performance on rejected applicants, present-day suitability, fairness certification, legal
  compliance, real credit decisions. The 5:1 ratio is illustrative; sensitivity is reported at 2:1 and 10:1.
- **Undocumented codes** may hide data errors: kept separate and reported, never recoded to look clean.
- **One cohort:** a random hold-out does not measure stability over time; stated next to every test metric.
- **Proxy effects:** excluding protected attributes does not remove them from LIMIT_BAL or EDUCATION; §7 reports how much.
- **Privacy:** `data/raw/` and `data/clean/` stay local (`.gitignore` excludes `data/*`); only aggregates and fictional
  examples are published.

## 12. Roles, gates, files
- Claude builds; ChatGPT wrote the brief and shortlist; Antigravity reruns the notebooks from scratch as QA; Divit approves
  the dataset, the withhold limits, publishing and the repo going public.
- EGM review done 2026-12-11 (`docs/review/egm_PLAN.md`); no unslop (not a web UI).
- **Create:** `requirements.txt`, `analysis/` (template kit: `_setup.py`, `_make_notebooks.py`, `config.json`, `data_io.py`,
  `_cells/`), `analysis/metrics.py`, `analysis/results.py`, `_build/prepare.py`, `_build/reconcile.py`,
  `_build/check_facts.py`, `_build/viz_style.py`, `_build/colorbrewer.py`, `_build/make_project_guide.py`, `_build/guide_kit.py`,
  `data/clean/credit.csv` and `reference.json` (local), `results/metrics.json`, `docs/audit.md`, `docs/reconciliation.md`,
  `docs/data_science_review.md`, `docs/analysis_gallery.md`, `README.md`, `docs/linkedin_post.md`.
- **Modify:** `D:\Wolf\PBI\_knowledge\tools_and_trends.md` (Phase 0), toolkit `LESSONS.md` (Phase 9).
- **Notebooks:** `00_load_clean`, `01_audit`, `02_eda`, `03_models`, `04_explain`, `05_fairness`, `06_review`, built from
  `analysis/_cells/`.
