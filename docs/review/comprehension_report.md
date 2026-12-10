# Stage 6: Comprehension test of docs/PLAN.md (2026-12-11)

Reviewer: egm-comprehension, fresh context, no document standard, no other file read. FeatureRange = lines 1–26; DetailedRange = lines 27–118.

## FeatureRange (lines 1-26)

**What this proposes**
An offline demonstration project (portfolio P08): train a credit-card default-risk score on the public UCI "Default of Credit Card
Clients" dataset, then pick one review threshold ("flag for review") or withhold the model. No lending decision is modelled.
Success: the logistic baseline reaches out-of-fold ROC-AUC above 0.70; the chosen model and threshold beat flag-all and flag-none on a
sealed test set at a 5:1 cost ratio; every published number traces to `results/metrics.json` and a reconciliation step (R1) passes;
five questions from a separate brief are answered with 95% bootstrap intervals; sex, age, marital status, their derivatives and ID are
never model features. The dataset pick and download still need Divit's approval.

**How the existing system works, per this document**
Nothing is built yet. Inputs are three other documents (brief, shortlist, kickoff), an external analysis standard and gate (ANALYSIS.md,
GATES.md), and a notebook-builder and chart-style kit reused from another project. The data: 30,000 Taiwanese clients, 22.12% default
rate, six months of history (April–September 2005) and an October 2005 outcome, odd column naming (PAY_0 then PAY_2, no PAY_1) and some
undocumented category codes. One cohort and one outcome window, so the test set must be a random stratified hold-out, not a time split.

## DetailedRange (lines 27-118)

**What this proposes**
Nine phases (0–8): setup (pinned environment, copied kit, SOURCE.md); audit (hard asserts, counted quality flags with decisions, a
leakage review with a timing table and a single-feature ROC-AUC stop at 0.85); reconciliation (one writer of the clean CSV, every
reference count computed two ways, hand-written metric functions checked against scikit-learn/Fairlearn); EDA (three notebooks);
models (20% sealed test split grouped by duplicate profile, a logistic pipeline and a tuned XGBoost, each with raw/sigmoid/isotonic
calibration chosen by Brier, a cost-minimising threshold grid at 5:1 plus 2:1 and 10:1, XGBoost only if clearly cheaper and about as well
calibrated, a test report with 2,000 paired bootstrap resamples, and a withhold rule on cost, leakage, a 3 pp calibration gap and
fairness); explanations (SHAP on the uncalibrated score, global charts, three fictional cases); fairness (MetricFrame by sex, age band and
marital status, bootstrap gaps, sparse-group marking, a proxy check, and a TPR/FPR gap above 10 pp with an interval excluding 0
triggering withholding); a written data-science review; publishing (README, LinkedIn post, PDF guide, retro). Claude builds, Antigravity
reruns as QA, Divit approves gated steps.

**How the existing system works, per this document**
The plan assumes these already exist: the UCI ZIP/XLS; the external toolkit (`viz_style.py`, `guide_kit.py`, `make_project_guide.py`,
LESSONS.md, tools_and_trends.md); the brief holding Q1–Q5 and the withhold rule; an "EGM review" step; a publishing channel called
TheDataWolf. Section numbers are offset from phase numbers: section N describes Phase N−2, so "§8" means Phase 6.

## Findings

No Blockers: every section could be paraphrased.

| # | Severity | Scope (citation) | Finding |
|---|---|---|---|
| K1 | Major | "0. Decision and success": "Q1–Q5 of the brief"; §9 | A success criterion and all of Phase 7 depend on five questions that are never stated or summarised. |
| K2 | Major | `results/metrics.json` (§0, §9, §10) | No phase says what writes it, when, or what it holds; R1 writes a different file (`data/clean/reference.json`). |
| K3 | Major | §5, §6 "payment ratio" | A model feature that is never defined (which payment over which bill; zero or negative bills). |
| K4 | Major | §4 "equal-frequency calibration gap", §6 "10-bin calibration table ... weighted gap", withhold "calibration gap exceeds 3 pp" | Unclear whether these are one quantity, how many bins, and whether the 3 pp test uses test or OOF predictions. |
| K5 | Major | §6 "EDUCATION and LIMIT_BAL are proxy-checked (§8)"; §8 "Proxy check" | Produces AUCs and a sensitivity run but no threshold or decision; "proxy-checked" implies a gate that does not exist. |
| K6 | Major | withhold rule "if any leakage flag is open"; §3 "stops the build until explained" | "Leakage flag" and "open" are undefined; who accepts an explanation and how a flag closes is not said. |
| K7 | Nit | §2 "copy `guide_kit.py` for Phase 9" | There is no Phase 9; means Phase 8. |
| K8 | Nit | section/phase numbering and "§N" references | §N ≠ Phase N; readers land in the wrong place. |
| K9 | Nit | §10 "results table = facts_source" | "facts_source" undefined. |
| K10 | Nit | §6 "start point 1/6" | No role in an exhaustive grid; the link to 1/(1+5) is not stated. |
| K11 | Nit | §6 "asserted by a flag file" | Who checks it and what happens if it exists is unstated. |
| K12 | Nit | §8 "counts as unresolved" | No way to resolve is described; gap computation with sparse extreme groups unclear. |
| K13 | Nit | §1, §6 PAY codes | Meaning of −2, −1, 0, 1–9 assumed; needed for "values ≥ 3 pooled". |
| K14 | Nit | §3 "AGE 21–79 (or the observed range, stated)" | The fallback means the assert can never fail. |
| K15 | Nit | §4 "PAY_0 → PAY_SEP etc." | Renaming scope unclear; §6 still uses BILL_AMT1–6 and PAY_AMT1–6. |
| K16 | Nit | header, §12 | Undefined local names: portfolio P08, GATES.md (no path), kickoff gate, playbook colours, action titles, TheDataWolf, Antigravity, EGM review, unslop, toolkit LESSONS.md, `_setup.py`, `_make_notebooks.py`, `config.json`, `analysis/_cells/`. |
| K17 | Nit | §6 Model choice | OOF bootstrap resample count missing; unclear whether each model's cost uses its own optimal threshold. |

Reviewer note: the brief, shortlist and kickoff were not opened, so some terms may be defined there.
