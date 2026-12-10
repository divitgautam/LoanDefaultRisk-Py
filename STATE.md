# STATE (overwrite, ≤ 30 lines; read before HANDOFF.md). Updated 2026-12-10 20:04 UTC by Claude.

**Project / current item:** LoanDefaultRisk-Py (portfolio P08). Phases 0-5 done. Model: logistic regression (C=0.1), t=0.145 at 5:1. Outcome: WITHHOLD (pre-seal gate failed: OOF FPR marital others vs married 10.9 pp, CI 3.9-17.7). Test cost 0.570 vs flag-all 0.779, AUC 0.771. Phase 6 done (SHAP: PAY_SEP leads, repayment status 43% of attribution). Next: Phase 7 fairness (05_fairness).
**Writer:** none (idle)
**Score / gates:** EGM done (docs/review/egm_PLAN.md); GATES.md "Analysis-only project" applies from here
**Toolkit:** analysis kit from the generic template `D:\Wolf\PBI\powerbi-modelling-mcp\template\analysis` copied 2026-12-11 (data_io, config, BOOKS adapted; kernel `loandefaultrisk`)
**Approved by Divit:** P08 and the `D:\Wolf\Python\<Name>-Py` folder type; UCI 350 download; withhold limits 3 pp / 10 pp; optional risk view out of scope (all 2026-12-11)
**Open (owner: task, prompt file):**
1. Claude: Phase 7 fairness (05_fairness: MetricFrame on test at t=0.145 and OOF, sparse groups, proxy check descriptive)
2. Done 2026-12-11: template v1.3.0 reads the kernel from config.json (toolkit commit, not pushed)
**Budgets used / left:** API none · tokens: start the build in a fresh session (this one is very long)
**Next step:** fresh session on D:\Wolf\Python\LoanDefaultRisk-Py: read STATE.md and docs/PLAN.md §7, build Phase 7 (retrain with _build/train.py if models/ is missing, about 10 min)
**Links:** repo none yet (local git, private when created) · gates `D:\Wolf\Wolf-Agent-System\GATES.md#analysis-only-project`
