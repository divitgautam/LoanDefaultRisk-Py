# EGM review of docs/PLAN.md: decisions (2026-12-11)

Mode: interactive, Stages 5–9, Goldfish context = brief, shortlist, kickoff. Split: feature range lines 1–26, detail 27–118.
Reports: `zoom_out_report.md` (5), `comprehension_report.md` (6), `critic_report.md` (7), `intermediate_zoom_out_report.md` (8),
`implementation_readiness_report.md` (9), `goldfish_review_report.md` (resolution, every stage). Divit chose "auto accept".

## Divit's decisions
- Withhold limits 3 pp (calibration gap) and 10 pp (TPR/FPR gap, CI excluding 0) are plan-chosen and approved.
- The kickoff's optional one-page Power BI or HTML risk view is out of scope for P08.
- No glossary of local names; the GATES.md and LESSONS.md paths were added.

## What changed in PLAN.md
- Sections renumbered so section N = Phase N; a new Phase 1 (prepare + kickoff gate) moved the gate to the start, with a miss path.
- Split stored as a `split` column by `prepare.py` (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`, fold 0 = test);
  `dup_group` on model features only.
- One final base model refit on all development data plus one sigmoid calibrator on its OOF scores; SHAP explains that model.
- Calibration and disparity checks run on OOF predictions before the test set is scored.
- `results/metrics.json` has named writers (`analysis/results.py`) and a check (`_build/check_facts.py`).
- Library metrics; own code only for cost and the calibration gap. R1 keeps two paths (xlrd vs pandas) as in MarketingROI.
- Payment ratio, the proxy sensitivity run, `ThresholdOptimizer` and the flag file dropped. Search spaces, rename map, sparse-group
  rule, bootstrap scheme (2,000 `dup_group` clusters), leakage-flag definition and a full file list added.
- Kit copied from the generic template, with `data_io.py` rewritten and `BOOKS` edited.

## Contested or declined
- Critic Blocker R1 (alternatives section) contested: the brief fixes the model pair; reduced to one line on rejected datasets.
- Zoom-out Z2 partly contested: R1 keeps the house two-path pattern; the audit moved into cell `01_audit`.
- Declined Nits: training-time fairness reductions, k-nearest SHAP averaging, DOI link, Edge dependency note.

## Residual risks (not re-reviewed)
- The plan grew from 118 to 189 lines (Stage 8 expected it to shrink); the growth is the file list, search spaces and definitions
  the readiness reviewers asked for.
- Unverified until Phase 0 installs packages: the StratifiedGroupKFold shuffle error, xgboost early-stopping behaviour, Fairlearn
  bootstrap options, Python 3.13 wheels for shap and xgboost.
- No re-audit round was run on the revised plan.
