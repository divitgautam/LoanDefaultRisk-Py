# Kickoff: LoanDefaultRisk-Py (portfolio P08, D:\Wolf\Portfolio\ROADMAP.md)

- **Decision / audience:** "Which credit-card clients are likely to default next month, why, and is the model fair across groups?"
  For a credit-risk lead who sets an approval or review threshold; decision = the threshold and whether the model can be used.
- **Type / gate:** Python analysis + ML; GATES.md "Analysis-only project" + `D:\Wolf\PBI\powerbi-modelling-mcp\docs\ANALYSIS.md`
  (complete analysis: audit, EDA, reconciliation, data science review, notebooks, chart gallery). Notebook and chart kit:
  `viz_style.py` and `_make_notebooks.py` from `D:\Wolf\PBI\MarketingROI-PBI\analysis` (reference build).
- **Inputs:** a public, citable credit-default dataset with a default label, repayment history and at least one protected
  attribute for the fairness check. Candidate: UCI "Default of Credit Card Clients" (Taiwan, 2005); ChatGPT confirms the
  licence and lists two alternatives (prompts/next_chatgpt.md). Divit downloads into `data/raw/`. No names or ids that
  identify a person; protected attributes are used only for the fairness audit, never as features in the final model
  unless the brief argues for it. facts_source = README results table.
- **Inputs checklist (before Step 1):** `data/raw/<file>` ✗ (waiting), `docs/brief.md` ✗ (ChatGPT), `docs/dataset_shortlist.md` ✗ (ChatGPT).
- **Deliverables / exclusions:** data audit, EDA, a logistic-regression baseline vs XGBoost (stratified CV, ROC-AUC and
  PR-AUC with bootstrap CIs, calibration curve, Brier score), threshold choice from a stated cost ratio, SHAP global and
  per-applicant explanations, fairness check with fairlearn (selection rate, TPR/FPR parity, by group, with CIs), executed
  notebooks generated from cell files, chart gallery, README, LinkedIn post, guide PDF, retro. Optional: a one-page Power BI
  or HTML risk view. Out of scope: causal claims, credit decisions for real people, reject inference, regulatory sign-off.
- **Owners:** code Claude; planning ChatGPT; QA Antigravity (rerun notebooks from scratch, check numbers vs README).
- **Review gates (GATES.md top):** EGM on `docs/PLAN.md` before building: yes (multi-day plan touching personal-type data).
  unslop: not a web UI.
- **First test:** is the label leak-free and the data usable? Smallest test: load it, check 30,000-ish rows, label rate,
  no column recorded after the default month, and a logistic baseline above 0.70 ROC-AUC on a held-out split. Fallback:
  the next dataset on the shortlist.
- **Budget / deadline:** no API spend; new venv with scikit-learn, xgboost, shap, fairlearn (Phase 0 checks current
  versions and adds a dated line to `D:\Wolf\PBI\_knowledge\tools_and_trends.md`). Approval needed: dataset pick
  (recommend UCI if its licence allows public portfolio use).
- **Next handoff:** ChatGPT → `docs/brief.md` + `docs/dataset_shortlist.md`; then Claude writes `docs/PLAN.md`, runs EGM, builds.
  Publishing (repo public, LinkedIn via TheDataWolf) needs Divit's approval.
