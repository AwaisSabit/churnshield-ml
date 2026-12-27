"""Input validation for frames and single customer records."""

import pandas as pd

from .schema import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_RANGES,
    TARGET,
)


def validate_frame(frame: pd.DataFrame, require_target: bool = True) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("expected a pandas DataFrame")
    if frame.empty:
        raise ValueError("data is empty")
    required = FEATURE_COLUMNS + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame[required].isna().any().any():
        bad = frame[required].columns[frame[required].isna().any()].tolist()
        raise ValueError(f"missing values in columns: {', '.join(bad)}")
    for column, (low, high) in NUMERIC_RANGES.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"column {column} must be numeric")
        if ((values < low) | (values > high)).any():
            raise ValueError(f"column {column} values must be between {low} and {high}")
    for column in BOOLEAN_FEATURES:
        if not set(frame[column].unique()).issubset({0, 1, True, False}):
            raise ValueError(f"column {column} must contain only 0 or 1")
    for column, allowed in CATEGORICAL_FEATURES.items():
        unknown = set(frame[column].unique()) - set(allowed)
        if unknown:
            raise ValueError(
                f"column {column} has unknown values: {sorted(unknown)} "
                f"(allowed: {', '.join(allowed)})"
            )
    if require_target and not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("target column churn must contain only 0 or 1")


def validate_customer(record: dict) -> dict:
    """Validate one customer dict and return a cleaned copy."""
    if not isinstance(record, dict):
        raise ValueError("customer record must be a JSON object")
    missing = [c for c in FEATURE_COLUMNS if c not in record]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    cleaned = {}
    for column, (low, high) in NUMERIC_RANGES.items():
        try:
            value = float(record[column])
        except (TypeError, ValueError):
            raise ValueError(f"field {column} must be a number") from None
        if not low <= value <= high:
            raise ValueError(f"field {column} must be between {low} and {high}")
        cleaned[column] = value
    for column in BOOLEAN_FEATURES:
        value = record[column]
        if isinstance(value, bool):
            cleaned[column] = int(value)
        elif value in (0, 1, "0", "1"):
            cleaned[column] = int(value)
        else:
            raise ValueError(f"field {column} must be 0 or 1")
    for column, allowed in CATEGORICAL_FEATURES.items():
        value = str(record[column]).strip().lower()
        if value not in allowed:
            raise ValueError(
                f"field {column} must be one of: {', '.join(allowed)}"
            )
        cleaned[column] = value
    return cleaned
