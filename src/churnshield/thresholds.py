"""Threshold analysis: what changes if we flag churn more or less eagerly."""

import numpy as np

from .metrics import evaluate_predictions

DEFAULT_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def threshold_analysis(y_true, y_probability, thresholds=None) -> list:
    """Evaluate the same probabilities at several decision thresholds."""
    thresholds = list(thresholds) if thresholds is not None else list(DEFAULT_THRESHOLDS)
    rows = []
    for threshold in thresholds:
        result = evaluate_predictions(y_true, y_probability, threshold=threshold)
        rows.append({
            "threshold": result["threshold"],
            "accuracy": result["accuracy"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "flagged": int((np.asarray(y_probability) >= threshold).sum()),
        })
    return rows


def best_f1_threshold(rows: list) -> dict:
    """Pick the analysed threshold with the highest F1 score."""
    if not rows:
        raise ValueError("no threshold rows to choose from")
    return max(rows, key=lambda row: row["f1"])
