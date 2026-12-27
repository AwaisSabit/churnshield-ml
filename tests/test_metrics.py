import pytest

from churnshield.metrics import evaluate_predictions
from churnshield.thresholds import best_f1_threshold, threshold_analysis

Y_TRUE = [0, 0, 1, 1, 1, 0]
Y_PROBA = [0.1, 0.6, 0.9, 0.4, 0.8, 0.2]


def test_perfect_predictions_score_one():
    result = evaluate_predictions([0, 1], [0.01, 0.99])
    assert result["accuracy"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["f1"] == 1.0


def test_confusion_matrix_counts():
    result = evaluate_predictions(Y_TRUE, Y_PROBA, threshold=0.5)
    cm = result["confusion_matrix"]
    assert cm == {"true_negative": 2, "false_positive": 1,
                  "false_negative": 1, "true_positive": 2}
    assert sum(cm.values()) == len(Y_TRUE)


def test_metrics_are_between_zero_and_one():
    result = evaluate_predictions(Y_TRUE, Y_PROBA)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0.0 <= result[key] <= 1.0


def test_support_and_positive_rate():
    result = evaluate_predictions(Y_TRUE, Y_PROBA)
    assert result["support"] == 6
    assert result["positive_rate"] == pytest.approx(0.5)


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0.5])


def test_empty_predictions_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions([], [])


def test_bad_threshold_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions(Y_TRUE, Y_PROBA, threshold=1.5)


def test_threshold_analysis_rows():
    rows = threshold_analysis(Y_TRUE, Y_PROBA, thresholds=[0.3, 0.5, 0.7])
    assert [row["threshold"] for row in rows] == [0.3, 0.5, 0.7]
    assert rows[0]["flagged"] >= rows[1]["flagged"] >= rows[2]["flagged"]


def test_lower_threshold_raises_recall():
    rows = threshold_analysis(Y_TRUE, Y_PROBA, thresholds=[0.3, 0.7])
    assert rows[0]["recall"] >= rows[1]["recall"]


def test_best_f1_threshold_picks_max():
    rows = threshold_analysis(Y_TRUE, Y_PROBA)
    best = best_f1_threshold(rows)
    assert best["f1"] == max(row["f1"] for row in rows)


def test_best_f1_threshold_empty_rejected():
    with pytest.raises(ValueError):
        best_f1_threshold([])
