# STATE (overwrite, ≤ 30 lines; read before HANDOFF.md). Updated 2026-12-10 19:55 UTC by Claude.

**Project / current item:** LoanDefaultRisk-Py (portfolio P08). Phase 1 done: credit.csv (30,000 rows, 6,636 defaults; dev 24,000 / test 6,000), kickoff gate PASS (ROC-AUC 0.7829). Next: Phase 2 audit.
**Writer:** none (idle)
**Score / gates:** EGM done (docs/review/egm_PLAN.md); GATES.md "Analysis-only project" applies from here
**Toolkit:** analysis kit from the generic template `D:\Wolf\PBI\powerbi-modelling-mcp\template\analysis` copied 2026-12-11 (data_io, config, BOOKS adapted; kernel `loandefaultrisk`)
**Approved by Divit:** P08 and the `D:\Wolf\Python\<Name>-Py` folder type; UCI 350 download; withhold limits 3 pp / 10 pp; optional risk view out of scope (all 2026-12-11)
**Open (owner: task, prompt file):**
1. Claude: Phase 2 audit (cell 01_audit → docs/audit.md, leakage screen on dev), then Phase 3 R1 (_build/reconcile.py)
2. Done 2026-12-11: template v1.3.0 reads the kernel from config.json (toolkit commit, not pushed)
**Budgets used / left:** API none · tokens: start the build in a fresh session (this one is very long)
**Next step:** fresh session on D:\Wolf\Python\LoanDefaultRisk-Py: read STATE.md and docs/PLAN.md §2, build Phase 2
**Links:** repo none yet (local git, private when created) · gates `D:\Wolf\Wolf-Agent-System\GATES.md#analysis-only-project`
