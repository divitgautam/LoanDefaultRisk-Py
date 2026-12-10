# P08 · Explainable loan default risk scorer

**Decision for a credit-risk lead.** Can a score based on six months of card history identify next-month defaults at lower simulated review cost than simple alternatives? Choose one review threshold for an offline demonstration or withhold the model.

**Population.** Existing Taiwanese card clients in UCI 350. Inputs end in September 2005. The next-month label is 1 for default. A positive prediction means “flag for review”. An unflagged record implies no lending decision.

## Choose the model and threshold

Reserve a stratified 20% test set. Keep exact duplicate profiles together. Compare regularised logistic regression with XGBoost on identical stratified folds, fitting preprocessing and calibration within training data. Use out-of-fold predictions for selection. Keep the test set sealed until the model and threshold are fixed.

Assume **5 cost units per missed default and 1 per false flag**. This illustrative ratio gives more weight to an unreviewed loss than to an unnecessary review. For calibrated probabilities, start at 1/6 (16.67%). Choose the common threshold minimising (5 × FN + FP) / N on validation predictions, breaking ties in favour of fewer flags. Repeat at 2:1 and 10:1 for sensitivity.

Prefer logistic regression unless XGBoost lowers validation cost with comparable calibration. Report the kickoff’s logistic ROC-AUC > 0.70 check on a development holdout. Investigate a miss before proceeding. Withhold the demo recommendation if held-out cost fails to beat both flag-all and flag-none, or if leakage, calibration or group disparities remain unresolved.

## Scorecard and audit

| Measure | Exact definition |
|---|---|
| ROC-AUC | Probability a random default scores above a random non-default, plus half the tie probability. |
| PR-AUC | Use average precision, the sum of precision × increase in recall over thresholds in increasing recall order. Compare with test prevalence. |
| Brier score | Mean of (predicted probability − binary outcome)². Lower is better. |
| Calibration | In each of 10 equal-frequency bins, compare mean predicted probability with observed default frequency. Report counts and the count-weighted mean absolute gap. |
| Selection, TPR and FPR | For each group, selection = (TP + FP) / N, TPR = TP / (TP + FN), FPR = FP / (FP + TN). For each rate, gap = highest minus lowest group rate in percentage points. |

Use Fairlearn to audit recorded sex, age bands (under 30, 30–44, 45–59, 60+) and marital status separately. Keep unknowns visible. Exclude all three, their derivatives and ID from predictors. Report denominators, undefined rates and 95% bootstrap intervals for rates, gaps and performance. Pair resamples across models. Review proxy effects and sparse groups before interpreting gaps.

## Five questions

1. How much does XGBoost improve ranking over logistic regression, if at all?
2. Which risk ranges show the largest calibration errors?
3. How do review volume and missed defaults change with the cost ratio?
4. Which repayment features drive global and anonymous case-level SHAP explanations?
5. At the same threshold, which groups face more false flags or missed defaults?

**Limits.** SHAP describes model behaviour. This single historical cohort cannot establish causality, performance on rejected applicants, current lending suitability, fairness certification or legal compliance. No real credit decisions.

**LinkedIn hook** — If two credit models rank borrowers equally well, which one sends fewer people for unnecessary review?
