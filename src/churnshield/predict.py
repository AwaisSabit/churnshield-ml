"""Load a saved bundle and score single customers or whole CSV files."""

from pathlib import Path

import joblib
import pandas as pd

from .schema import FEATURE_COLUMNS
from .validation import validate_customer, validate_frame


def load_bundle(model_path) -> dict:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"model file not found: {path} (run the train command first)"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(f"file {path} is not a ChurnShield model bundle")
    return bundle


def risk_band(probability: float) -> str:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def predict_one(bundle: dict, record: dict, threshold: float = None) -> dict:
    """Score one customer dict; invalid fields raise ValueError."""
    cleaned = validate_customer(record)
    frame = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    threshold = bundle.get("threshold", 0.5) if threshold is None else threshold
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return {
        "churn_probability": round(probability, 4),
        "will_churn": bool(probability >= threshold),
        "risk_band": risk_band(probability),
        "threshold": threshold,
        "model": bundle.get("model_name", "unknown"),
    }


def predict_batch(bundle: dict, frame: pd.DataFrame, threshold: float = None) -> pd.DataFrame:
    """Score every row of a frame; returns the input plus prediction columns."""
    validate_frame(frame, require_target=False)
    threshold = bundle.get("threshold", 0.5) if threshold is None else threshold
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    probabilities = bundle["pipeline"].predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    result = frame.copy()
    result["churn_probability"] = [round(float(p), 4) for p in probabilities]
    result["will_churn"] = probabilities >= threshold
    result["risk_band"] = [risk_band(float(p)) for p in probabilities]
    return result
