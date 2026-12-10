# Stage 5: Initial zoom-out review of docs/PLAN.md (2026-12-11)

Target: `D:\Wolf\Python\LoanDefaultRisk-Py\docs\PLAN.md` (118 lines). Goldfish context: `docs/brief.md`, `docs/dataset_shortlist.md`, `docs/kickoff.md`.
Reviewers: egm-zoom-out (standard zoom-out-standard), egm-inventive-catalyst (Mode: REVIEW). Both ran in fresh contexts.

## A. Zoom-out (simplicity and scope)

Context check passes: the goal (one review threshold or withhold, 5:1 cost ratio, fairness audit) is clear and the plan covers
the brief and kickoff. The issues are extra machinery and the order of the phases, not missing scope.
Verdict: revise before building. No blockers; 5 Majors.

| # | Severity | Scope (citation) | Finding |
|---|---|---|---|
| Z1 | Major | §4 "**Metric functions** (`analysis/metrics.py`): own implementations of ROC-AUC ... asserted equal to scikit-learn or Fairlearn to 1e-9" | Copies of library functions add nothing once they must match the library. Use `roc_auc_score`, `average_precision_score`, `brier_score_loss` and `MetricFrame`; write only the cost function and the count-weighted 10-bin calibration gap, each with one test. |
| Z2 | Major | §4 "`reconcile.py` computes every reference number two independent ways"; §3 `_build/audit.py` vs §5 `00_load_clean` / `01_audit` | ANALYSIS.md R1 asks that headline numbers be recomputed from the clean tables and asserted. Two code paths double the code; the audit and reconciliation are also done twice (`_build/` scripts and notebooks). Keep `prepare.py` as the only writer; put the audit and R1 asserts in cells 00/01, computed once and compared with the shortlist counts. |
| Z3 | Major | §6 calibration "`CalibratedClassifierCV`, cv=5, inside the training folds" with "C chosen ... by inner CV", "20-configuration random search ... early stopping on an inner split" | Three nested CV levels, repeated for 3 calibration options and 2 models; early stopping inside the calibrator is awkward. Fix n_estimators once by early stopping, use sigmoid for both models, try isotonic only if the 10-bin gap fails. |
| Z4 | Major | §6 kickoff gate only in Phase 4; kickoff "First test ... a logistic baseline above 0.70 ROC-AUC on a held-out split. Fallback: the next dataset" | The cheap go/no-go comes after the audit, reconciliation, metrics module and EDA. Run a smoke test right after Phase 0. |
| Z5 | Major | §8 "a model without EDUCATION and LIMIT_BAL as a sensitivity run"; "`ThresholdOptimizer` run ... never the shipped model" | Not asked for. The brief says "Review proxy effects", which the proxy ROC-AUCs answer. Drop both; add the sensitivity run later only if proxy AUCs are high. |
| Z6 | Nit | §7 "Fallback if shap and xgboost versions clash" | Plans for a clash nobody has seen; Phase 0 pins versions. |
| Z7 | Nit | §6 "asserted by a flag file"; "start point 1/6" | Implementation detail; "start point" means nothing for an exhaustive grid; report 1/6 as a reference. |
| Z8 | Nit | §2 "statsmodels, ... seaborn, ... jinja2, pypdfium2" | Name each dependency's use; Wilson intervals need only scipy; seaborn overlaps viz_style; guide-only packages belong to Phase 8. |
| Z9 | Nit | header "**Not approved or downloaded yet:**"; §2 "`data/SOURCE.md`: URL, download date ..." | Files show the download is done; remove stale steps so the builder does not redo them. |
| Z10 | Nit | §6 "calibration gap exceeds 3 pp"; §8 "gap above 10 pp" | Not in the brief ("unresolved"); label them plan-chosen thresholds. |

Smallest version that meets the brief (reviewer's summary): smoke-test gate first; library metrics plus two custom functions;
audit and R1 in the notebook cells; one calibration method; fairness `MetricFrame` plus proxy AUCs only.

## B. Inventive catalyst (false compromises)

Two Major false compromises and three Nits.

| # | Severity | Scope (citation) | False compromise | Proposed resolution |
|---|---|---|---|---|
| C1 | Major | §6 "Withhold rule", §8 "Fairlearn `MetricFrame` on the test set at the chosen threshold", §6 "The test set is read once" | Calibration and fairness are first measured on the sealed test set, so a failure can only mean "withhold"; the brief's "unresolved" assumes a chance to resolve. | Run the same MetricFrame, calibration gap and gap rules on the out-of-fold development predictions as a pre-seal gate; the test set then confirms. Report how many pre-seal changes were made; OOF gaps come from fold models, so they will not match test gaps exactly. |
| C2 | Major | §6 "`CalibratedClassifierCV`, cv=5"; §7 "explanations are of the uncalibrated score; calibration is monotone" | cv=5 averages five base + calibrator pairs, so there is no single score for SHAP to explain, and "monotone" does not hold for the average; isotonic steps can move a block of tied rows across the threshold. | Two stages: one base model fitted on all development data (SHAP explains it); one calibrator fitted on the base model's OOF scores (prefit / FrozenEstimator). The threshold becomes a cut on the raw margin; report rows tied at the threshold. |
| C3 | Nit | §8 "`ThresholdOptimizer` ... (it needs the protected attribute at decision time)" | Treats decision-time fixes as the only fairness mitigation. | Name training-time reductions (`ExponentiatedGradient`) as an exploration or in "Considered and rejected", with the reason. |
| C4 | Nit | §3 "exact duplicate profiles (all columns except ID and target ...)"; §4 `dup_group` | The duplicate key includes SEX, AGE, MARRIAGE, so identical feature vectors can fall on both sides of the split. | Define `dup_group` on the model feature columns; report counts for both definitions. |
| C5 | Nit | §7 "three fictional profiles built from medians" | Column-wise medians can form an unrealistic input; derived ratios may not match. | Per risk band, average the SHAP vectors of the k ≥ 50 nearest real development rows and show feature ranges, not rows. |

Not checked by the reviewers: run time of the fits; the bootstrap ignoring `dup_group`.
