# Stage 8: Intermediate zoom-out of docs/PLAN.md (2026-12-11)

Reviewer: egm-zoom-out (zoom-out-standard), fresh context. Goldfish context: brief, shortlist, kickoff, and the Stage 5–7 reports.
PLAN.md was not edited between stages; this stage audits the fixes those reports propose.

**Verdict: apply the fixes, shrunk. No Blockers.** Applied as written, the fixes add about 25–35 lines (mostly R1, R6-Q4, K11, K16).
Applied as below, they add about 12 short lines, and the Stage 5 cuts (Z1, Z2, Z5, Z6, Z7) remove more than that, so the plan shrinks.

## Conflicts between reports

| # | Sev | Conflict | Resolution |
|---|---|---|---|
| X1 | Major | R1 (Blocker, new "Alternatives considered" section) vs the brief, which already fixes the model pair ("Compare regularised logistic regression with XGBoost on identical stratified folds") | Downgrade to Nit. One header line with the shortlist's reasons for #2 and #3; no model or validation trade-off section. |
| X2 | Major | K11 (who checks the flag file) vs Z7 (remove it) | Keep Z7: "The test set is scored once, after the model and threshold are fixed." |
| X3 | Major | K5 (proxy check implies a gate) vs Z5 (drop sensitivity run, ThresholdOptimizer) | Wording only: "proxy AUCs reported (§8), descriptive only". No gate, no extra model. |
| X4 | Major | R4 (state OOF as the gate) vs Z4 (smoke test after setup) | The Phase 0 smoke test is the kickoff gate: logistic regression on a stratified held-out split of development data. Phase 4 OOF AUC is reported, not the gate. Miss path: investigate; if unexplained, fall back to the next dataset with question and horizon revised. |
| X5 | Nit | R5 cites `reconcile.py`, which Z2 deletes | Name the file cell 00 writes. |
| X6 | Nit | R3's CI pass rule vs Z10 | Allowed, but label it plan-chosen next to 3 pp and 10 pp. |
| X7 | Nit | Z3 vs C2 | Merge: one base model per family on all development data + one sigmoid calibrator fitted on its OOF scores; isotonic only if the gap fails. Removes the cv=5 nesting and gives SHAP one score; answers K4. |

## Comprehension fixes (K)

| Id | Action | Note |
|---|---|---|
| K1 | Shrink | Q1–Q5 one line each in §9, from the brief. |
| K2 | Accept | Notebooks 03–05 write `results/metrics.json` (scorecard, cost, CIs, fairness). |
| K3 | Shrink | Define payment ratio in one line or drop it (the brief asks for no engineered features). |
| K4 | Accept | One definition: 10 equal-frequency bins, count-weighted mean absolute gap; 3 pp rule on OOF first, then test. |
| K5 | Shrink | See X3. |
| K6 | Shrink | Leakage flag = column dated after September 2005 or single-feature AUC > 0.85; closes when dropped or explained in `docs/audit.md`. No sign-off workflow. |
| K7, K8 | Accept | Renumber sections to match phases (also fixes N5 and "Phase 9"). |
| K9 | Accept | Define or delete "facts_source". |
| K10 | Accept | 1/6 as a reference, not a start point. |
| K11 | Reject | See X2. |
| K12 | Shrink | C1 gates on OOF before sealing; fail → withhold; no mitigation loop. |
| K13 | Accept | One line on PAY codes. |
| K14 | Accept | Fixed range or no assert. |
| K15 | Accept | Rename PAY columns only, and say so. |
| K16 | Reject | Except the GATES.md path. No glossary. |
| K17 | Accept | "2,000 paired resamples; each model at its own OOF-optimal threshold." |

## Critic fixes (R, N)

| Id | Action | Note |
|---|---|---|
| R1 | Shrink, Nit | See X1. |
| R2 | Shrink | "Withholding with evidence is a valid outcome; demo criteria: withhold rule." Do not copy the triggers into Success. |
| R3 | Accept | "Lower (5·FN+FP)/N than both"; flag-all binds; CI rule optional (X6). |
| R4 | Accept, adjusted | See X4. |
| R5 | Accept | See X5. |
| R6 | Shrink | CI wherever one exists; Q2 Wilson per bin; reject Q4 bootstrap stability (the brief asks intervals only for rates, gaps, performance). |
| R7 | Accept | One line: credit-risk lead and problem. |
| R8 | Accept | Pointer to §11; optional Power BI/HTML risk view out of scope. |
| R9 | Accept | Same as Z9. |
| N1–N7, N9–N12 | Accept | Wording only. N8 optional. |

## Earlier catalyst items

Keep C1 (OOF gates before sealing), C2 (via X7), C4 (`dup_group` on model features, one count). Reject C3 and C5 (against Z5; the brief
asks only for anonymous case-level explanations).

Not checked: GATES.md and ANALYSIS.md. If ANALYSIS.md requires a separate reconciliation step, X5 and Z2 need revisiting.
