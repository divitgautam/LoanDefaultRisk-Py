# P08 · Ranked credit-default datasets

All three files were read without payment or sign-in. Counts and rates below come from the original files linked here, before cleaning. The positive class is the adverse outcome. Only the first dataset directly answers the proposed next-month card question.

## 1. UCI · Default of Credit Card Clients — recommended

**Why first:** Six ordered months of repayment, statement and payment history precede an explicit next-month outcome, so the prediction cutoff can be documented.

[UCI record 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Direct ZIP](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip) · No sign-in.

**Citation.** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H). The UCI record’s License section states “Creative Commons Attribution 4.0 International” (CC BY 4.0).

**Rows and horizon.** 30,000 records. The workbook’s “default payment next month” field contains 6,636 ones (22.12%) and 23,364 zeros. Taiwan, April–September 2005 history. October 2005 follows from the next-month label. There is one outcome window, so a chronological holdout across cohorts is unavailable.

**Columns.** ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0 and PAY_2 through PAY_6, BILL_AMT1–6, PAY_AMT1–6 and the outcome. Drop ID. Reserve sex, age and marital status for the audit. Assess education and limit as potential proxies.

**Audit risks.** The XLS has two header rows. PAY_0 is September, PAY_2 is August and there is no PAY_1. Keep the target out of feature engineering. The workbook contains EDUCATION 0, 5 and 6 (14, 280 and 51 rows), MARRIAGE 0 (54 rows) and PAY_0 values −2 and 0 (2,759 and 14,737 rows). UCI’s published coding leaves these unexplained. Preserve raw values and distinguish unknowns from documented categories. Check all six status fields, duplicate profiles and negative balances before recoding. Historical client records from one market offer limited evidence for present-day use.

## 2. OpenML · Credit-Risk-Dataset, version 1

**Why second:** Its larger sample is useful for an age audit, but the timing of the recorded credit history and default horizon is unspecified.

[OpenML 43454](https://www.openml.org/d/43454) · [Metadata and licence](https://www.openml.org/api/v1/json/data/43454) · [Direct ARFF](https://openml.org/data/v1/download/22102279/Credit-Risk-Dataset.arff) · No sign-in.

**Citation.** Derrick (creator listed by OpenML). *Credit-Risk-Dataset*, version 1, OpenML dataset 43454. The metadata field “data_set_description.licence” states “CC0: Public Domain”. Use this specific release and cite the record. [CC0 terms](https://creativecommons.org/publicdomain/zero/1.0/).

**Rows and horizon.** 32,581 loans. loan_status = 1 for 7,108 defaults (21.82%) and 0 for 25,473 non-defaults. No observation dates or outcome horizon are supplied. The repository upload date cannot establish the lending period.

**Columns.** person_age, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, loan_percent_income, cb_person_default_on_file and cb_person_cred_hist_length. Audit age only. No monthly repayment sequence, sex or marital status.

**Audit risks.** Maximum recorded age is 144. Check employment length, missing interest rates and duplicates. Exclude grade, interest rate and prior-default flags from any pre-decision model until their availability before the outcome is established. The upstream sampling and synthetic status are unclear. Use only as an undated benchmark.

## 3. UCI · South German Credit

**Why third:** The corrected codebook is useful for checking label direction, but oversampling and small groups limit calibration and fairness comparisons.

[UCI record 573](https://archive.ics.uci.edu/dataset/573/south+german+credit) · [Direct ZIP with codebook](https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip) · No sign-in.

**Citation.** *South German Credit* [Dataset]. (2020). UCI Machine Learning Repository. [DOI 10.24432/C5QG88](https://doi.org/10.24432/C5QG88). The UCI record’s License section states “Creative Commons Attribution 4.0 International” (CC BY 4.0).

**Rows and horizon.** 1,000 actual loans sampled from 1973–1975. The supplied codetable.txt defines kredit = 0 as bad (300, 30.00%) and 1 as good (700). Recode bad to positive. This is contractual repayment performance over the loan term. It cannot support a next-month default claim.

**Columns.** Checking status, duration, credit history, purpose, amount, savings, employment duration, instalment rate, combined personal status and sex, other debtors, residence duration, property, age, other instalment plans, housing, existing credits, job, dependants, telephone, foreign-worker status and kredit.

**Audit risks.** UCI reports heavy oversampling of bad loans. Population prevalence and calibrated absolute risk require external information. Audit age and exclude the combined personal-status field and foreign-worker indicator from predictors. Avoid inferring standalone sex or marital status from the combined codes. Expect wide confidence intervals in small groups.

## Portfolio use and first checks

For both UCI datasets, include the citation, source link, [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/) and a description of changes. Keep raw records local. Publish aggregate results, use fictional feature combinations for worked examples and avoid displaying identifiable rows or rare combinations.

After Divit selects the source, record the raw file hash and reconcile outcome counts to the figures above. Document feature timing before fitting. Assess the kickoff’s baseline gate on development data. If a fallback is needed, revise the question and horizon explicitly before comparing models.
