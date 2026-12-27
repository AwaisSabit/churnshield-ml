# ChurnShield

Customer churn prediction with honest held-out evaluation: three models
trained on the same split, compared on data none of them saw during
training, with the winner saved for single-customer and batch scoring.

Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

## What it does

- Generates a deterministic **synthetic** customer dataset (seed 42) from a
  known logistic process, or trains on your own CSV with the same schema.
- Preprocesses properly: numeric features scaled for logistic regression,
  categorical features one-hot encoded, unknown categories ignored safely.
- Compares **Logistic Regression**, **Random Forest** and
  **HistGradientBoosting** on a stratified held-out test split.
- Reports accuracy, precision, recall, F1, ROC-AUC and the confusion
  matrix for every model, plus threshold analysis and the strongest
  features (coefficients or importances) of the selected model.
- Saves the selected pipeline with joblib and scores customers through a
  CLI: one record as JSON or flags, or a whole CSV in batch.
- Validates every input against the schema with clear error messages.

## Data honesty

The bundled data is synthetic, not real customer records. It is generated
by `src/churnshield/data.py` with seed 42, so anyone can reproduce the
exact numbers below. Because the generating process is logistic, logistic
regression winning is expected here; on real data the ranking could
easily flip. Treat the metrics as a pipeline check, not a business claim.
To use real data, pass `--data your_customers.csv` with the columns in
`src/churnshield/schema.py` (15 feature columns plus a `churn` target).

## Held-out results (actual run, synthetic data, seed 42)

6,000 rows, 4,500 train / 1,500 held-out test, held-out churn rate 0.344,
decision threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| logistic_regression | 0.7600 | 0.7042 | 0.5213 | 0.5991 | 0.7919 |
| random_forest | 0.7360 | 0.6456 | 0.5155 | 0.5733 | 0.7625 |
| gradient_boosting | 0.7320 | 0.6370 | 0.5136 | 0.5687 | 0.7454 |

Confusion matrix of the selected model (logistic regression):
TN=871, FP=113, FN=247, TP=269. Lowering the threshold to 0.40 raises
recall to 0.6705 and F1 to 0.6455 while flagging 556 of 1,500 customers,
which is the better operating point if catching churners matters more
than false alarms. The strongest signals are contract type and tenure,
followed by payment method, support tickets and late payments.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# Train, compare models, save the winner and write the report
PYTHONPATH=src .venv/bin/python -m churnshield train

# Score one customer from a JSON file
PYTHONPATH=src .venv/bin/python -m churnshield predict --json-file examples/customer.json

# Score one customer with flags
PYTHONPATH=src .venv/bin/python -m churnshield predict --tenure-months 3 --contract-type month-to-month --support-tickets 4

# Score a CSV of customers
PYTHONPATH=src .venv/bin/python -m churnshield batch --input examples/customers.csv --output artifacts/scored_customers.csv

# Write the synthetic dataset to CSV
PYTHONPATH=src .venv/bin/python -m churnshield generate-data --output artifacts/customers.csv
```

Training writes `artifacts/churnshield_model.joblib`,
`artifacts/evaluation_report.json` and
`artifacts/evaluation_report.md`. Artifacts are gitignored; model files
are never committed. Installing the package (`pip install .`) also gives
a `churnshield` console command with the same subcommands.

Example prediction for `examples/customer.json` (new month-to-month
customer, high charges, several support tickets and late payments):

```json
{
  "churn_probability": 0.9762,
  "will_churn": true,
  "risk_band": "high",
  "threshold": 0.5,
  "model": "logistic_regression"
}
```

## Project layout

```text
src/churnshield/
  schema.py      feature columns, categories and valid ranges
  data.py        synthetic generator, CSV loading, stratified split
  validation.py  frame and single-record validation
  features.py    preprocessing pipeline
  models.py      the three candidate pipelines
  metrics.py     held-out evaluation metrics
  thresholds.py  threshold analysis
  importance.py  feature importance / coefficients
  train.py       train, compare, select and save
  predict.py     load bundle, score one or many customers
  report.py      JSON and Markdown evaluation reports
  cli.py         generate-data / train / predict / batch commands
tests/           69 tests across data, validation, metrics, training,
                 prediction and the CLI
examples/        sample customer JSON and CSV
docs/            model card
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

69 tests, all passing.

## Limits

- Synthetic data only by default; no claim about any real business.
- No hyperparameter search, calibration or cross-validation; one
  stratified split keeps the comparison simple and readable.
- Probabilities are not calibrated, so treat them as rankings with a
  risk band rather than exact odds.
- No fairness audit; region and senior-citizen features are included for
  teaching purposes and should be reviewed before any real use.
- Batch scoring loads the whole CSV into memory.

## License

MIT
