"""Train all candidate models, compare them honestly, save the winner."""

from pathlib import Path

import joblib
import pandas as pd

from .config import DEFAULT_CONFIG, Config
from .data import generate_synthetic, split_data
from .importance import feature_importance
from .logging_setup import get_logger
from .metrics import evaluate_predictions
from .models import build_models
from .report import write_report
from .schema import FEATURE_COLUMNS
from .thresholds import threshold_analysis

logger = get_logger(__name__)


def train_all(frame: pd.DataFrame, config: Config = DEFAULT_CONFIG,
              data_source: str = "synthetic (seed 42)") -> dict:
    """Fit every candidate on the train split; score on held-out test data.

    Returns a result dict with the fitted pipelines and the report.
    Nothing is written to disk here; see :func:`train_and_save`.
    """
    config.validate()
    x_train, x_test, y_train, y_test = split_data(
        frame, test_size=config.test_size, random_state=config.random_state
    )
    pipelines, model_metrics, probabilities = {}, {}, {}
    for name, pipeline in build_models(config.random_state).items():
        logger.info("training %s on %d rows", name, len(x_train))
        pipeline.fit(x_train, y_train)
        proba = pipeline.predict_proba(x_test)[:, 1]
        pipelines[name] = pipeline
        probabilities[name] = proba
        model_metrics[name] = evaluate_predictions(
            y_test, proba, threshold=config.threshold
        )
        logger.info("%s held-out ROC-AUC %.4f", name, model_metrics[name]["roc_auc"])

    best_model = max(model_metrics, key=lambda n: model_metrics[n]["roc_auc"])
    report = {
        "data_source": data_source,
        "n_rows": int(len(frame)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "test_positive_rate": float(y_test.mean()),
        "threshold": config.threshold,
        "best_model": best_model,
        "models": model_metrics,
        "threshold_analysis": threshold_analysis(y_test, probabilities[best_model]),
        "feature_importance": feature_importance(pipelines[best_model]),
    }
    return {"pipelines": pipelines, "report": report, "best_model": best_model}


def save_bundle(result: dict, config: Config = DEFAULT_CONFIG) -> Path:
    """Persist the selected pipeline plus the metadata prediction needs."""
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": result["pipelines"][result["best_model"]],
        "model_name": result["best_model"],
        "threshold": config.threshold,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": result["report"]["models"][result["best_model"]],
    }
    joblib.dump(bundle, config.model_path)
    logger.info("saved %s to %s", result["best_model"], config.model_path)
    return config.model_path


def train_and_save(config: Config = DEFAULT_CONFIG, frame: pd.DataFrame = None,
                   data_source: str = None) -> dict:
    """End-to-end: data, training, model file and evaluation report."""
    if frame is None:
        frame = generate_synthetic(config.n_samples, config.random_state)
        data_source = data_source or (
            f"synthetic, deterministic generator, seed {config.random_state}"
        )
    result = train_all(frame, config, data_source=data_source or "provided CSV")
    model_path = save_bundle(result, config)
    json_path, md_path = write_report(
        result["report"], config.report_json_path, config.report_md_path
    )
    result["paths"] = {
        "model": str(model_path),
        "report_json": str(json_path),
        "report_md": str(md_path),
    }
    return result
