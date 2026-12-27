import pytest

from churnshield.config import Config
from churnshield.data import generate_synthetic
from churnshield.train import train_all


@pytest.fixture(scope="session")
def frame():
    return generate_synthetic(2000, random_state=7)


@pytest.fixture(scope="session")
def trained(frame):
    return train_all(frame, Config(n_samples=2000, random_state=7))


@pytest.fixture()
def customer():
    return {
        "tenure_months": 4,
        "monthly_charges": 5200,
        "total_charges": 20800,
        "support_tickets": 4,
        "late_payments": 2,
        "usage_gb": 55,
        "download_speed_mbps": 240,
        "senior_citizen": 0,
        "has_partner": 0,
        "has_dependents": 0,
        "paperless_billing": 1,
        "contract_type": "month-to-month",
        "payment_method": "cash",
        "internet_service": "fiber",
        "region": "central",
    }
