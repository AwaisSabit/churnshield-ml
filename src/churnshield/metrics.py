"""Held-out evaluation metrics, computed the same way for every model."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_probability, threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix."""
    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability, dtype=float)
    if y_true.shape != y_probability.shape:
        raise ValueError("y_true and y_probability must have the same shape")
    if len(y_true) == 0:
        raise ValueError("cannot evaluate empty predictions")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y_pred = (y_probability >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability))
        if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": {
            "true_negative": int(matrix[0][0]),
            "false_positive": int(matrix[0][1]),
            "false_negative": int(matrix[1][0]),
            "true_positive": int(matrix[1][1]),
        },
        "support": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
    }
