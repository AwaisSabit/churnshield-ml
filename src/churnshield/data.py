"""Deterministic synthetic churn data, plus CSV loading and splitting.

The bundled data is synthetic on purpose: it is generated from a known
logistic process with a fixed seed so results are reproducible and no
real customer records are involved. See the README for the honest
limits of that choice. Real CSV files with the same schema can be
loaded with :func:`load_csv`.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import ALL_COLUMNS, CATEGORICAL_FEATURES, FEATURE_COLUMNS, TARGET


def generate_synthetic(n_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic customer table with a known churn process."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    rng = np.random.default_rng(random_state)

    tenure = rng.integers(0, 73, size=n_samples)
    contract = rng.choice(
        CATEGORICAL_FEATURES["contract_type"], size=n_samples, p=[0.55, 0.25, 0.20]
    )
    internet = rng.choice(
        CATEGORICAL_FEATURES["internet_service"], size=n_samples, p=[0.45, 0.40, 0.15]
    )
    payment = rng.choice(
        CATEGORICAL_FEATURES["payment_method"],
        size=n_samples,
        p=[0.35, 0.25, 0.15, 0.25],
    )
    region = rng.choice(CATEGORICAL_FEATURES["region"], size=n_samples)

    base_charge = np.where(internet == "fiber", 4500, np.where(internet == "dsl", 2800, 1200))
    monthly = np.clip(base_charge + rng.normal(0, 700, n_samples), 500, 12000).round(2)
    total = (monthly * np.maximum(tenure, 1) + rng.normal(0, 500, n_samples)).clip(0).round(2)
    support = rng.poisson(1.2, n_samples)
    late = rng.poisson(0.7, n_samples)
    usage = np.clip(rng.normal(180, 110, n_samples), 0, 1200).round(1)
    speed = np.where(internet == "fiber", rng.normal(220, 60, n_samples),
                     np.where(internet == "dsl", rng.normal(45, 15, n_samples), 0))
    speed = np.clip(speed, 0, 1000).round(1)

    senior = rng.random(n_samples) < 0.16
    partner = rng.random(n_samples) < 0.48
    dependents = rng.random(n_samples) < 0.30
    paperless = rng.random(n_samples) < 0.62

    # Known latent process: short tenure, month-to-month contracts, high
    # charges, support tickets and late payments raise churn risk.
    logit = (
        -0.9
        - 0.045 * tenure
        + 1.15 * (contract == "month-to-month")
        - 0.55 * (contract == "two-year")
        + 0.00016 * monthly
        + 0.34 * support
        + 0.42 * late
        - 0.0016 * usage
        + 0.45 * (internet == "fiber")
        - 0.35 * partner
        - 0.25 * dependents
        + 0.30 * paperless
        + 0.35 * (payment == "cash")
        - 0.30 * (payment == "auto-debit")
        + rng.normal(0, 0.55, n_samples)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < probability).astype(int)

    frame = pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total,
        "support_tickets": support,
        "late_payments": late,
        "usage_gb": usage,
        "download_speed_mbps": speed,
        "senior_citizen": senior.astype(int),
        "has_partner": partner.astype(int),
        "has_dependents": dependents.astype(int),
        "paperless_billing": paperless.astype(int),
        "contract_type": contract,
        "payment_method": payment,
        "internet_service": internet,
        "region": region,
        TARGET: churn,
    })
    return frame[ALL_COLUMNS]


def load_csv(path) -> pd.DataFrame:
    """Load a customer CSV and validate it against the schema."""
    frame = pd.read_csv(path)
    validate_frame(frame, require_target=True)
    return frame[ALL_COLUMNS]


def validate_frame(frame: pd.DataFrame, require_target: bool = True) -> None:
    """Raise ValueError with a clear message if the frame breaks the schema."""
    from .validation import validate_frame as _validate

    _validate(frame, require_target=require_target)


def split_data(frame: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """Stratified train/test split so both sides keep the churn rate."""
    validate_frame(frame, require_target=True)
    train, test = train_test_split(
        frame, test_size=test_size, random_state=random_state,
        stratify=frame[TARGET],
    )
    return (
        train[FEATURE_COLUMNS].reset_index(drop=True),
        test[FEATURE_COLUMNS].reset_index(drop=True),
        train[TARGET].reset_index(drop=True),
        test[TARGET].reset_index(drop=True),
    )
