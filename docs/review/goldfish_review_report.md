Status: resolved (auto accept by Divit, 2026-12-11; applied to docs/PLAN.md)

# Goldfish Annotated Review Report

**Target:** `docs/PLAN.md` (full file, lines 1–118). Stage 9 chose "Resolve findings with agent". Stage 7 findings were not
resolved at their own gate, so this report resolves the findings of every stage (5–9) together. One rewrite of PLAN.md applies
them all. Ids refer to the stage reports in this folder: Z/C = `zoom_out_report.md`, K = `comprehension_report.md`,
R/N = `critic_report.md`, X = `intermediate_zoom_out_report.md`, B/M = `implementation_readiness_report.md`.
Layout: one row per finding group (about 90 raw findings), not one block per finding, to keep the report readable.

## Needs Divit (ESCALATE)

| # | Finding | Why it needs you | Proposed |
|---|---|---|---|
| E1 | M17, Z10, T-11: the 3 pp calibration limit and the 10 pp TPR/FPR limit are not in the brief | The brief says only "unresolved"; binding limits are your decision | Keep 3 pp and 10 pp, labelled "plan-chosen, approved by Divit 2026-12-11" |
| E2 | R8, D-N1: the kickoff's optional one-page Power BI or HTML risk view is neither in nor out | Scope is your call | Out of scope for P08 (notebooks, review and README only) |
| E3 | K16: about 15 local names (TheDataWolf, Antigravity, unslop, playbook colours ...) are undefined | Only a zero-context reader needs them; the builders already know them | No glossary; add the two missing paths only (GATES.md, toolkit LESSONS.md) |

## Blockers

| Id | Reviewer | Suggestion | Justification | Proposed edit |
|---|---|---|---|---|
| R1 | design, structural | CONTEST (keep a one-line fix) | The model pair and validation are fixed by the brief ("Compare regularised logistic regression with XGBoost on identical stratified folds"), so they are not plan choices needing an alternatives section. The dataset rejection reasons are real and missing. | Header: one line with the shortlist's reasons for rejecting #2 (no dates or horizon; age 144) and #3 (oversampled bads; loan-term outcome; 1,000 rows). |
| B1 | readiness, codebase | PROPOSE FIX | Split is used in the audit, made in modelling, stored nowhere; the call as written is underspecified. | `prepare.py` (new Phase 1) writes `split` and `dup_group` into `credit.csv`: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, fold 0 = test; `dup_group` on the model feature columns (C4), singletons get their own id. Audit and leakage screen run after it. |
| B2 | readiness, codebase (+ C2, Z3, X7) | PROPOSE FIX | No final refit; `CalibratedClassifierCV(cv=5)` leaves no single model to test or explain. | Final model = one base pipeline per family refit on all development data with hyperparameters from one search on all development data, plus one sigmoid calibrator fitted on its out-of-fold scores (isotonic only if the OOF gap exceeds 3 pp). SHAP explains that base model; logistic SHAP summed from encoded columns to source features. |
| B3 | readiness, codebase (+ K2) | PROPOSE FIX | `results/metrics.json` has no writer or check. | `analysis/results.py` `record(key, value)` merges into `results/metrics.json`; 03 writes `models.*`, `threshold.*`, `test.*`; 04 `explain.*`; 05 `fairness.*`; 06 review numbers. `_build/check_facts.py` asserts every number in the README results table and chart headlines against `metrics.json` and `reference.json`. |

## Major

| Id | Suggestion | Proposed edit (short) |
|---|---|---|
| R2, D-M1, S-2 | PROPOSE FIX | §0: project success = every gate run, numbers reconcile, decision reached either way with evidence; demo recommendation = withhold rule passes. |
| R3, D-M2, X6 | PROPOSE FIX | "Lower (5·FN + FP)/N than flag-all (the binding baseline, ≈ 0.779) and flag-none (≈ 1.106), with the paired-bootstrap 95% CI of model minus flag-all below 0 (plan-chosen)". Cost ratio direction stated in §0. |
| R4, Z4, X4, M11 | PROPOSE FIX | New Phase 1 gate: logistic baseline on a grouped 20% hold-out of development data, ROC-AUC > 0.70, run right after `prepare.py`. Miss: investigate; if unexplained, fall back to shortlist #2 with the question and horizon revised. Phase 5 OOF AUC is reported, not the gate. |
| R5, M5-T2, X5 | PROPOSE FIX | "Every result number in the README and `docs/data_science_review.md` comes from `results/metrics.json`; dataset counts from `data/clean/reference.json`." R1 expanded at first use. |
| R6, D-M5 | PROPOSE FIX (shrunk per X) | 95% CI wherever one exists; "no clear difference" only when the CI of a difference includes 0; Q2 uses Wilson intervals per bin; Q4 is descriptive (mean abs SHAP ranking, no CI). |
| R7 | PROPOSE FIX | One line: the credit-risk lead asks whether a six-month-history score lowers simulated review cost versus flag-all and flag-none. |
| R8 | PROPOSE FIX | §0 pointer to §11 (not claimed); optional risk view per E2. |
| R9, Z9, T-4/5, C-N1 | PROPOSE FIX | Header: approved and downloaded 2026-12-11, hashes in `data/SOURCE.md`; Phase 0 verifies the hashes instead of recording them. §1 renamed "Scope figures (from the shortlist; to be reconciled in R1)". |
| Z1, M14 | PROPOSE FIX | Drop own copies of library metrics; call `roc_auc_score`, `average_precision_score`, `brier_score_loss`, `MetricFrame`. Write only `cost()` and `calib_gap()` (10 equal-frequency bins on rank, count-weighted mean absolute gap), each tested on a hand-built case. |
| Z2, M13 | PROPOSE FIX, partly CONTEST | Contest the "one path" part: the house R1 pattern is two paths (`D:\Wolf\PBI\MarketingROI-PBI\_build\reconcile.py`: raw file without pandas vs pandas on clean data), which catches `prepare.py` bugs. Fix: path A reads the XLS with `xlrd` cell reads, path B pandas on `credit.csv`; R1 passes when both agree exactly and match the shortlist counts; a shortlist mismatch is reported and stops the build until explained. Accept the other part: audit lives in cell `01_audit` only (no `_build/audit.py`). |
| Z3, M5 | PROPOSE FIX | Tuning nested inside each outer fold, all splits grouped by `dup_group`. Logistic C ∈ {0.001, 0.01, 0.1, 1, 10, 100, 1000}; XGBoost 20 random configurations: max_depth 2–6, learning_rate 0.02–0.2 (log), min_child_weight 1–20, subsample 0.6–1.0, colsample_bytree 0.6–1.0; n_estimators by early stopping (50 rounds, cap 2,000) on a grouped 20% split of the training fold, inner CV 3 folds, log loss. |
| Z5, K5, X3, M10 | PROPOSE FIX | Proxy check descriptive only: a logistic model per protected attribute from the model features, one-vs-rest macro ROC-AUC, reported. Drop the sensitivity run and the `ThresholdOptimizer` run. |
| C1, K4, K12 | PROPOSE FIX | Pre-seal gate: calibration gap and disparity rule run on OOF development predictions before the test set is scored; a failure is reported and leads to withhold (no mitigation loop). Test set confirms. |
| K1 | PROPOSE FIX | Q1–Q5 listed one line each in the review section, copied from the brief. |
| K3, M6 | PROPOSE FIX | Drop payment ratio (undefined; the brief asks for no engineered features); keep utilisation_k = BILL_AMT_k ÷ LIMIT_BAL. |
| K6, M12 | PROPOSE FIX | Leakage flag = a column describing a month after September 2005, or single-feature ROC-AUC (direction-adjusted, max(AUC, 1 − AUC)) above 0.85 on development data. It closes when the column is dropped or its reason is written in `docs/audit.md`. |
| K7, K8, M18, N5 | PROPOSE FIX | Renumber: section N = Phase N. |
| M1–M4 | PROPOSE FIX | Copy the generic template `D:\Wolf\PBI\powerbi-modelling-mcp\template\analysis` (per ANALYSIS.md); rewrite `data_io.py` to load `credit.csv` (no date column); set `config.json` keys; edit `BOOKS` in `_make_notebooks.py` to the six notebooks and their cell files; `viz_style.py` and `colorbrewer.py` into `_build/`. |
| M7, K15 | PROPOSE FIX | Full rename map: PAY_0, PAY_2…PAY_6 → PAY_SEP…PAY_APR; BILL_AMT1…6 → BILL_SEP…BILL_APR; PAY_AMT1…6 → PAYAMT_SEP…PAYAMT_APR; target → `default`. |
| M8, K17 | PROPOSE FIX | Flag when p ≥ t; each model at its own OOF-optimal threshold; threshold fixed inside the bootstrap; 2,000 resamples of `dup_group` clusters everywhere. |
| M9 | PROPOSE FIX | Sparse groups are reported but left out of the gap that triggers withholding; undefined rates shown as "undefined". |
| M15 | PROPOSE FIX | New "Files" section listing every file created or modified; per-phase exit check = `python analysis/_make_notebooks.py` runs the phase's notebooks without error; `_build/check_facts.py` before publish. ANALYSIS.md publish items (gallery, README Analysis section, recommendations as tests) in scope. |
| M16, K14 | PROPOSE FIX | AGE asserted 21–79 (the shortlist range); every flag gets a decision; timing check written as a pass condition. |
| M19 | PROPOSE FIX | "null results stated". |
| Z7, K10, K11, X2 | PROPOSE FIX (K11 CONTEST via Z7) | Remove the flag file and "start point"; "the test set is scored once, after the model and threshold are fixed"; 1/6 reported as the theoretical threshold for a calibrated score. |

## Nits

PROPOSE FIX (cheap, wording): N1 (October 2005 inferred), N2 (grouped hold-out), N3 (BILL and PAY_AMT month mapping, source UCI notes),
N4 (only PAY_0 code counts known; PAY_2–PAY_6 come from the audit), N6 (preamble heading), N7 (one `viz_style.py` source),
N10–N12 (brief's terms, "withhold the demo recommendation", target named `default`), Z8 (each dependency's use; drop statsmodels, use
`viz_style.wilson()`), C-N6 (`handle_unknown="ignore"`), "overstates" → "does not measure", flag-none cost = r × default rate,
dependence plot month (utilisation_SEP), multiple comparisons: Holm across Q1–Q5 tests.

DECLINE: C3 (training-time fairness reductions; against Z5), C5 (k-nearest SHAP averaging; the brief asks only for anonymous case-level
examples; fictional profiles are checked to pass through the pipeline), Z6 (keep a one-line SHAP fallback; it costs nothing), N8 (DOI already
in the header), C-N2 Edge dependency (known kit behaviour, recorded in LESSONS), C-N4 (Fairlearn bootstrap options: check in Phase 0).

## Counts
Blockers 4 (1 contested to a one-line fix, 3 fixes) · Majors fixed: all, Z2 partly contested · Escalated 3 · Nits: 14 fixed, 6 declined.
