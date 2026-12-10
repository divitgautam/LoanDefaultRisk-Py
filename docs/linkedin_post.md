# LinkedIn post: LoanDefaultRisk-Py

**Attach, in this order:**
1. `docs/key_insights.png` (portrait)
2. `docs/approach.png`
3. `docs/ds/03_test_cost.png` (beats both rules, yet withheld)
4. `docs/fairness/02_gaps.png` (the one gap that broke the rule)
5. `docs/eda/01_default_by_pay_sep.png`
6. `docs/explain/01_importance.png`
7. `docs/ds/05_cost_ratio.png`

Upload as one multi-image post. If you want fewer, keep 1, 3 and 4.

Repo: not created yet. Create it (private), make it public with Divit's OK, then replace the link line below.
Post through the TheDataWolf workflow (scheduling, log and metrics). Check the character count before posting (limit 3,000).

---

## Post text (copy from here)

I built a credit default model that beat both simple rules on the test set. Then I withheld it.

The data: 30,000 credit card clients from Taiwan (2005), six months of bills, payments and repayment status each. The task: flag clients for review so that a missed default (5 units) and a needless review (1 unit) cost as little as possible.

What the model did on 6,000 clients it had never seen:
- Review cost 0.570 per client, against 0.779 for flagging everyone and 1.106 for flagging no one.
- ROC-AUC 0.771, well calibrated (average gap 1.8 pp).
- XGBoost ranked a little better (0.784), but its cost saving was not clear, so the simpler logistic model stayed.

Why it was withheld: before opening the test set, the same rules ran on out-of-fold predictions. Clients with marital status "others" were wrongly flagged 10.9 pp more often than married clients (interval 3.91 to 17.69 pp). The limit, set before training, was 10 pp. The plan said: no second attempt, no tuning until it passes. So the answer is no.

Things that held up:
- Repayment status is the signal. Two or more months late in September: 70% default, against 13% to 17% for on-time codes.
- The cost ratio decides the workload more than the model does: from 2:1 to 10:1, flags rise from 197 to 786 per 1,000.
- Leaving protected attributes out does not remove them. The other features predict marital status with AUC 0.69.

What would change the answer: scoring about 52,773 clients from a later cohort without acting on the scores, to confirm or clear the gap. The "others" group had only 257 development rows.

How it was built: plan reviewed before any code, counts reconciled two ways, nested grouped cross-validation, intervals from a bootstrap over duplicate client profiles, SHAP explanations, and a script that checks every number in the README against the results file.

The lesson: decide what "not good enough" means before you see the results, and then keep to it.

Data: Yeh (2009), UCI Machine Learning Repository, CC BY 4.0.
Code and full review: (GitHub link once public)

Where do you draw the line between a fair-enough model and one you hold back?

#Python #DataScience #MachineLearning #ResponsibleAI
