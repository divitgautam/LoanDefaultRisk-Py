# For ChatGPT: brief + dataset shortlist (written by Claude, 2026-12-10)

**Paste into:** ChatGPT (Codex desktop). Divit pastes one line: `[ChatGPT] Read D:\Wolf\Python\LoanDefaultRisk-Py\prompts\next_chatgpt.md and do it.`
**Staging (if you cannot write to the destination):** give the two files in chat; Claude places them and checks SHA-256.

**Context:** New Python ML portfolio project: Explainable Loan Default Risk Scorer (P08 in D:\Wolf\Portfolio\ROADMAP.md):
logistic baseline vs XGBoost, SHAP explanations, fairness check with fairlearn. Planning lane is yours; Claude builds.
**Read first:** `D:\Wolf\Python\LoanDefaultRisk-Py\docs\kickoff.md`, `D:\Wolf\Portfolio\ROADMAP.md`,
`D:\Wolf\PBI\powerbi-modelling-mcp\docs\ANALYSIS.md` (skim).
**Do:**
1. `docs/dataset_shortlist.md`: 3 public datasets with a binary default label, repayment or credit history, and at least
   one protected attribute (sex, age, marital status or similar) for a fairness audit. First candidate to assess: UCI
   "Default of Credit Card Clients". For each: URL, licence (quote the licence name and where it is stated), citation,
   rows, label rate, date range, columns, sign-in needed or not, red flags (leakage, undocumented codes such as
   out-of-range category values, synthetic data). Rank them; first = your pick with one reason.
2. `docs/brief.md` (≤ 1 page): question, audience, the decision (threshold, use or not), metrics with exact definitions
   (ROC-AUC, PR-AUC, Brier, calibration, selection rate, TPR and FPR gaps), a stated cost ratio of a missed default vs a
   wrongly flagged client (with the reason), 5 questions the data can answer honestly, which protected attributes are
   audited and whether any may be a model feature, what we will NOT claim (causality, real lending decisions, legal
   compliance), and a LinkedIn hook in one line.
**Constraints:** no paid datasets; licence must allow public portfolio use; never invent numbers; no data that identifies a person.
**Done when:** both files exist. Log ≤ 6 lines in `D:\Wolf\Python\LoanDefaultRisk-Py\HANDOFF.md` (UTC time), move this file
to `prompts\done\2026-12-10_chatgpt_brief.md`.
