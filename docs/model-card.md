# Model card: ChurnShield

## Purpose

Estimate the probability that a subscription customer churns, so a
retention team can prioritise outreach. This is a teaching and portfolio
project; it is not deployed anywhere.

## Data

- Default: synthetic data from a deterministic generator (seed 42,
  6,000 rows). No real customer records are used or included.
- Optional: a user-supplied CSV with the schema in
  `src/churnshield/schema.py`.
- Features: tenure, monthly and total charges, support tickets, late
  payments, usage, download speed, four yes/no flags, contract type,
  payment method, internet service and region.
- Target: `churn` (1 = churned, 0 = stayed).

## Models compared

Logistic Regression (scaled numerics), Random Forest (300 trees) and
HistGradientBoosting, each behind the same one-hot encoding. The model
with the highest held-out ROC-AUC is selected and saved.

## Evaluation

One stratified split: 4,500 train / 1,500 held-out test. Metrics reported
on the held-out split only: accuracy, precision, recall, F1, ROC-AUC and
the confusion matrix, plus threshold analysis at 0.30–0.70. Full numbers
from the reference run are in the README and regenerated into
`artifacts/evaluation_report.md` on every training run.

## Intended use and limits

- Intended: learning the train/compare/select/predict workflow, and as a
  starting point for a real churn model with real data.
- Not intended: decisions about real customers without retraining on
  representative data, calibration, and a fairness review. Region and
  senior-citizen features can act as proxies and need scrutiny before
  any real use.
- Probabilities are uncalibrated rankings, not exact odds.
- The synthetic generating process is logistic, so logistic regression
  winning the comparison is expected and says nothing about real data.
