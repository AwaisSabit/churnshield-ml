import json

from churnshield.config import Config
from churnshield.importance import feature_importance
from churnshield.models import MODEL_NAMES
from churnshield.report import report_to_markdown, write_report
from churnshield.train import train_and_save


def test_all_models_are_evaluated(trained):
    assert set(trained["report"]["models"]) == set(MODEL_NAMES)


def test_best_model_has_highest_roc_auc(trained):
    report = trained["report"]
    best = report["best_model"]
    for metrics in report["models"].values():
        assert report["models"][best]["roc_auc"] >= metrics["roc_auc"]


def test_held_out_metrics_are_strong_but_not_perfect(trained):
    for metrics in trained["report"]["models"].values():
        assert 0.6 < metrics["roc_auc"] < 0.99
        assert metrics["support"] == trained["report"]["n_test"]


def test_report_counts_add_up(trained):
    report = trained["report"]
    assert report["n_train"] + report["n_test"] == report["n_rows"]


def test_threshold_analysis_in_report(trained):
    rows = trained["report"]["threshold_analysis"]
    assert len(rows) == 5
    assert rows[0]["threshold"] == 0.3


def test_feature_importance_returned(trained):
    items = trained["report"]["feature_importance"]
    assert 0 < len(items) <= 15
    assert "feature" in items[0]


def test_logistic_coefficients_available(trained):
    pipeline = trained["pipelines"]["logistic_regression"]
    items = feature_importance(pipeline, top_n=5)
    assert len(items) == 5
    assert "coefficient" in items[0]


def test_random_forest_importance_available(trained):
    pipeline = trained["pipelines"]["random_forest"]
    items = feature_importance(pipeline, top_n=5)
    assert "importance" in items[0]
    assert items[0]["importance"] >= items[-1]["importance"]


def test_markdown_report_mentions_models(trained):
    text = report_to_markdown(trained["report"])
    for name in MODEL_NAMES:
        assert name in text
    assert "ROC-AUC" in text


def test_write_report_creates_both_files(trained, tmp_path):
    json_path, md_path = write_report(
        trained["report"], tmp_path / "r.json", tmp_path / "r.md"
    )
    loaded = json.loads(json_path.read_text())
    assert loaded["best_model"] == trained["report"]["best_model"]
    assert md_path.read_text().startswith("# ChurnShield")


def test_train_and_save_writes_artifacts(tmp_path):
    config = Config(n_samples=1200, random_state=5, artifacts_dir=tmp_path)
    result = train_and_save(config)
    assert (tmp_path / "churnshield_model.joblib").exists()
    assert (tmp_path / "evaluation_report.json").exists()
    assert (tmp_path / "evaluation_report.md").exists()
    assert result["best_model"] in MODEL_NAMES


def test_config_validation():
    import pytest
    with pytest.raises(ValueError):
        Config(n_samples=10).validate()
    with pytest.raises(ValueError):
        Config(test_size=0.9).validate()
    with pytest.raises(ValueError):
        Config(threshold=1.0).validate()
