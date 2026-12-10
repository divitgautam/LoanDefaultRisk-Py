# Stage 7: Critic review of docs/PLAN.md, FeatureRange lines 1–26 (round 1, 2026-12-11)

Reviewers (fresh contexts, Goldfish context = brief.md, dataset_shortlist.md, kickoff.md):
egm-design (feature-spec-standard): 1 Blocker, 5 Major, 7 Nit · egm-structural (feature-spec-standard): 5 Major, 9 Nit ·
egm-style (no standard): 4 Major, 12 Nit. No reviewer failed. Duplicates are merged below; ids show the source reviewers
(D = design, S = structural, T = style).

All three confirmed that the scope counts (30,000 rows; 6,636 defaults = 22.12%; EDUCATION 0/5/6 = 14/280/51; MARRIAGE 0 = 54;
PAY_0 −2/0 = 2,759/14,737) match the shortlist.

## Blocker / Major (merged)

| Id | Sev | Sources | Scope (quote) | Finding | Suggested fix |
|---|---|---|---|---|---|
| R1 | Blocker | D-B1, S-1 | header "shortlist #1, UCI ..." | No alternatives: shortlist #2 (OpenML: no dates or horizon, age 144) and #3 (South German: oversampled bads, loan-term outcome, 1,000 rows) are rejected without reasons; model and validation choices are not justified in the feature range. | Add "Alternatives considered": dataset (with the shortlist's reasons), model pair, validation design, one trade-off each. |
| R2 | Major | D-M1, S-2 | "The chosen model and threshold beat both flag-all and flag-none ..." | Withholding is a valid decision, yet beating the baselines is listed as success; the withhold triggers (calibration > 3 pp, open leakage flag, fairness rule) and the kickoff's "no column recorded after the default month" are missing from Success. | Split: project success (analysis complete, decision reached either way with evidence) vs demo recommendation (cost beats baseline, calibration ≤ 3 pp, no open leakage flag, disparity rule passes). |
| R3 | Major | D-M2, T-10 | "beat both flag-all and flag-none ... at the 5:1 cost ratio" | "Beat" names no measure or margin. At 22.12% defaults, flag-all costs ≈ 0.779 per client and flag-none 1.106, so flag-all is the binding baseline. A win inside the noise would count. | "Lower (5·FN + FP)/N than flag-all, with the paired-bootstrap 95% CI of the difference below 0"; define the 5:1 direction here. |
| R4 | Major | D-M3, S-3, T-1, T-9 | "out-of-fold ROC-AUC > 0.70 on development data" | Kickoff says "held-out split", brief "development holdout"; the substitution is unstated and a miss has no action (kickoff: next dataset; brief: investigate first; shortlist: revise question and horizon). | State OOF as the chosen reading; add the miss path: investigate, then fall back with the question and horizon revised. |
| R5 | Major | D-M4, T-2, S-8 | "Every number in the README and the review comes from `results/metrics.json`, and R1 reconciliation passes" | Dataset counts go to `data/clean/reference.json`; citation year and DOI are not results; "the review" is ambiguous; R1 is defined only at §4. | "Every result number in the README and `docs/data_science_review.md` comes from `results/metrics.json`; dataset counts from `data/clean/reference.json`"; expand R1 at first use. |
| R6 | Major | D-M5, T-3, S-11 | "answered with 95% bootstrap intervals, or with 'no clear difference'" | The "or" allows no interval; Q2 (where calibration is worst) and Q4 (which features drive SHAP) are rankings, not differences. | Always report a 95% CI; say "no clear difference" only when the CI of a difference includes 0; Q2 per-bin CIs; Q4 descriptive with top-k stability across bootstrap resamples. |
| R7 | Major | S-4, D-N1 | §0 "Decision and success" | No audience or problem statement (credit-risk lead; does a six-month-history score lower review cost vs simple alternatives). | One-line problem statement naming the credit-risk lead. |
| R8 | Major | S-5, D-N1 | §0–§1 vs §11 | Non-goals and risks live only in §11; kickoff out-of-scope items and the optional one-page risk view are not decided. | Pointer to §11 in §0; state the optional view as out of scope (or in). |
| R9 | Major | T-4, D-N3, T-5 | "Scope facts (from the shortlist; reconciled in Phase 2)"; "Not approved or downloaded yet" | Stale: the download is done and approved (2026-12-11), but the figures are still unreconciled shortlist values presented as facts. | Header: approved and downloaded 2026-12-11 (hashes in `data/SOURCE.md`); heading "Scope figures (from the shortlist; to be reconciled in Phase 2)". |

## Nits (merged)

| Id | Sources | Scope | Finding / fix |
|---|---|---|---|
| N1 | D-N4, S-12, T-12 | "outcome October 2005" | Inferred from the next-month label; mark "inferred". |
| N2 | D-N7, S-13, T-16 | "random stratified hold-out" | Add "grouped by duplicate profile"; one spelling of hold-out. |
| N3 | D-N5, T-14 | "(1 = September … 6 = April)" | Applies to BILL_AMT and PAY_AMT; source is the UCI variable notes, not the shortlist; note a September payment may settle the August bill. |
| N4 | D-N6, T-15 | "PAY_0: 2,759 and 14,737" | Only PAY_0 counts known; say Phase 1 produces PAY_2–PAY_6; prose instead of slash lists; add "rows". |
| N5 | S-7, T-11 | "reconciled in Phase 2" | Section and phase numbers are offset; cite section numbers. |
| N6 | S-6 | lines 3–8 | Heading-less preamble; add "## Sources and standards". |
| N7 | S-9, T-7 | line 8 "Kit" | Two sources for `viz_style.py`; name one with one path style; GATES.md needs a path. |
| N8 | S-10 | lines 3, 5, 7 | Link the UCI record and DOI. |
| N9 | S-14 | line 14 | Covered by R4. |
| N10 | T-6 | "metric contract … hook" | Use the brief's terms (Scorecard; LinkedIn hook). |
| N11 | T-8 | "withhold the model" | Brief says "withhold the demo recommendation"; use one term. |
| N12 | T-13 | label / target / outcome | One name for the target column. |

Not checked by reviewers: GATES.md and ANALYSIS.md contents; lines 27–118 (Stage 9).
