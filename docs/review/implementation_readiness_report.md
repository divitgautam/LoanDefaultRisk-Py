# Stage 9: Implementation readiness of docs/PLAN.md, DetailedRange lines 27–118 (round 1, 2026-12-11)

Reviewers (fresh contexts; Goldfish context = brief, shortlist, kickoff; codebase reviewer also read the kit, template, guide_kit,
ANALYSIS.md, GATES.md): egm-implementation-readiness 3 Blocker / 14 Major / 6 Nit (verdict: not ready to build) ·
egm-codebase-details 0 / 13 / 9 · egm-style 0 / 14 / 14. No reviewer failed. Merged below (I = readiness, C = codebase, T = style).

Checked consistent by the codebase reviewer: GATES.md has the "Analysis-only project" section and the `docs/review/egm_<plan>.md`
rule; `tools_and_trends.md` and the toolkit `LESSONS.md` exist; `.gitignore` excludes `data/*`; Python 3.13 is present.

## Blockers

| Id | Sources | Scope (quote) | Finding | Fix |
|---|---|---|---|---|
| B1 | I-B1, C-M5, C-M8 | §3 "Single-feature ROC-AUC per column on development data"; §6 "20% sealed test set with `StratifiedGroupKFold` (groups = `dup_group`, seed 42)" | The split is used in Phase 1 but made in Phase 4 and stored nowhere; `dup_group` comes in Phase 2. `StratifiedGroupKFold` has no 20% setting, and `random_state` without `shuffle=True` raises ValueError in scikit-learn. | `prepare.py` writes a `split` column: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, fold 0 = test; singletons get their own `dup_group`. Leakage AUC screen runs after that. |
| B2 | I-B2, C-M11, (Stage 5 C2, Stage 8 X7) | §6 calibration "`CalibratedClassifierCV`, cv=5"; §7 "explanations are of the uncalibrated score" | No final refit step; fold-specific hyperparameters; cv=5 keeps 5 base models, so the tested and explained model is undefined. | Final hyperparameters from one search on all development data; one base model refit on all development data; one calibrator fitted on its OOF scores; SHAP explains that base model; logistic SHAP summed back from encoded columns to source features. |
| B3 | I-B3, C-M12, (Stage 6 K2) | §9 "every chart headline asserted against `results/metrics.json`" | No writer, key list, merge rule or checking script. | Name writer per key group (03 `models.*`, 04 `explain.*`, 05 `fairness.*`), list keys, name the check that asserts README and headlines. |

## Major

| Id | Sources | Scope | Finding / fix |
|---|---|---|---|
| M1 | C-M1 | §2 "Copy the analysis kit" | Kit cells import `data_io.facts()`, which parses a `date` column and reads MarketingROI config keys at import: KeyError here. Say `data_io.py` is rewritten for `credit.csv`; give `config.json` keys. |
| M2 | C-M2 | §2 | ANALYSIS.md says copy `powerbi-modelling-mcp\template\analysis` (generic, with `data_science_review.md` and `analysis_gallery.md` templates), not a past project. Use the template. |
| M3 | C-M3 | §2, §12 | `BOOKS` in `_make_notebooks.py` is hard-coded to MarketingROI notebooks; list the edit and the cell files per notebook. |
| M4 | C-M4 | §2 | `viz_style.py` destination unstated; it needs `colorbrewer.py` beside it or silently falls back. Name `_build/` for both and the brand, accent, sequential values. |
| M5 | I-M1, I-M2, I-M3, C-M10 | §6 tuning and calibration | Missing: 7 C values, XGBoost ranges, early-stopping split and cap, inner folds, nesting inside outer folds, grouping by `dup_group` (calibration cv=5 is ungrouped). Early stopping with no `eval_set` inside wrappers fails. Fix with Stage 8 X7: fix `n_estimators` from one early-stopping pre-run; all inner and calibration splits grouped. |
| M6 | I-M4, C-M9, T-9, (K3) | §5, §6 "payment ratio" | No formula, no bill pairing (PAY_AMT1 pays BILL_AMT2?), no rule for zero or negative bills. Define or drop. |
| M7 | I-M5, C-M9, T-Nit, (K15) | §4 "PAY_0 → PAY_SEP etc." | Give the full rename map, including the target. |
| M8 | I-M6, I-M7, C-N5, (R3, K17) | §6 threshold and model choice | Own-optimal vs common threshold; threshold fixed or re-optimised per resample; resample count; rows vs `dup_group` clusters; p ≥ t or p > t; point estimate vs CI in the withhold rule. |
| M9 | I-M8, T-12, C-N8 | §8 "Groups with fewer than 100 rows or 20 defaults are marked sparse" | Whether sparse groups enter the gap that triggers withholding (MARRIAGE 0 ≈ 11 test rows); undefined rates (brief asks to report them); bootstrap scheme. |
| M10 | I-M9, T-13, C-N7, (K5, Stage 8 X3) | §8 "Proxy check" | Classifier, multiclass AUC averaging, consequence. Stage 8: descriptive only, drop the sensitivity run. |
| M11 | I-M10, (R4, Stage 8 X4) | §0 kickoff gate | No step or miss rule. Stage 8: smoke test after Phase 0 is the gate; miss → investigate, then fall back. |
| M12 | I-M11, T-5, (K6) | §3 "stops the build until explained"; §6 "any leakage flag is open" | Direction-adjusted AUC, where explanations go, how a flag closes. |
| M13 | I-M12, C-M6, T-6, T-7, (Z2) | §4 "pandas groupby vs numpy on the raw XLS" | numpy cannot read XLS. Reuse MarketingROI `_build/reconcile.py` pattern: path A `xlrd` cell reads, path B pandas on clean data; or adopt Z2 (single path in cell 00). Name file (`reference.json` vs kit's `reference_kpis.json`); define R1 pass. |
| M14 | I-M13, C-M7, T-8, (Z1) | §4 "each asserted equal to scikit-learn or Fairlearn to 1e-9" | Cost and calibration gap have no library reference; `calibration_curve(strategy="quantile")` drops empty bins and gives no counts. Test those two on hand-built cases; state tie handling. |
| M15 | I-M14, C-M13, C-N9 | whole range; §12 | No file list (create/modify), no test runner, no per-phase exit check; `docs/audit.md` writer unclear (`_build/audit.py` vs `01_audit`); ANALYSIS.md publish items (gallery, README Analysis section, recommendations as tests) neither in nor out. |
| M16 | T-2, T-3, T-4, (K14) | §3 "AGE 21–79 (or the observed range, stated)"; "Flags (counted, each with a decision)"; "every feature ends by September 2005" | An assert that cannot fail; two flags with no decision; the timing check written as a fact instead of a pass condition. |
| M17 | T-11, (Z10) | §6 "Withhold rule (from the brief)" | 3 pp and 10 pp are not in the brief. Label them plan-chosen; Divit approves them. |
| M18 | T-1, C-N2, (K7) | §2 "copy `guide_kit.py` for Phase 9" | No Phase 9; renumber sections to match phases. |
| M19 | T-14 | §9 "nulls stated" | "Null" means missing values in §3; write "null results". |

## Nits (merged)

- Header and §2: data already downloaded; SOURCE.md and LICENSE_source.txt exist (C-N1, Z9).
- `guide_kit` needs headless Edge at a fixed path and carries Power BI helpers; `pypdfium2` is unused by it (C-N2, Z8).
- Reuse `viz_style.wilson()`; `boot_ci()` is unpaired, so the paired bootstrap needs its own function (C-N3).
- Fairlearn `MetricFrame` bootstrap options (`n_boot`, `ci_quantiles`): confirm against the pinned version before writing a custom resampler (C-N4, unverified).
- One-hot encoder needs `handle_unknown="ignore"`; EDUCATION 0 has 14 rows (C-N6).
- "start point 1/6" (I-N3, C-N5, T, Z7, K10); flag file (T, Z7, K11).
- Signed log1p formula, which amounts, dependence-plot month, "typical PAY patterns", multiple-comparisons method, `config.json` "pattern", dated line content, flag-none cost as r × default rate (T Nits, I-N4, I-N5).
- "overstates stability over time" → "does not measure"; `data/clean/` must stay git-ignored (covered by `data/*`) (T Nits).
- Undefined local names and LESSONS.md path (T Nit; Stage 8 rejects a glossary except paths).
- Python 3.13 wheels for shap and xgboost unverified; check in Phase 0 (I-N6).

Not checked: whether the XLS opens with xlrd, real group sizes (60+ band), installable versions. Two library claims are the reviewers'
and unverified until Phase 0 installs the packages: `StratifiedGroupKFold` raising ValueError for `random_state` without `shuffle=True`
(B1), and xgboost early stopping failing without `eval_set` inside wrappers (C-M10). The fixes above avoid both either way.
