import pytest

from churnshield.predict import load_bundle, predict_batch, predict_one, risk_band
from churnshield.schema import FEATURE_COLUMNS
from churnshield.train import save_bundle
from churnshield.config import Config


@pytest.fixture(scope="module")
def bundle(trained, tmp_path_factory):
    directory = tmp_path_factory.mktemp("artifacts")
    config = Config(artifacts_dir=directory)
    path = save_bundle(trained, config)
    return load_bundle(path)


def test_predict_one_returns_probability(bundle, customer):
    result = predict_one(bundle, customer)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert isinstance(result["will_churn"], bool)
    assert result["risk_band"] in {"low", "medium", "high"}


def test_risky_customer_scores_higher_than_loyal_one(bundle, customer):
    loyal = dict(customer, tenure_months=60, contract_type="two-year",
                 support_tickets=0, late_payments=0, usage_gb=400,
                 monthly_charges=2500, payment_method="auto-debit",
                 has_partner=1, has_dependents=1)
    assert (predict_one(bundle, customer)["churn_probability"]
            > predict_one(bundle, loyal)["churn_probability"])


def test_predict_one_rejects_invalid_record(bundle, customer):
    customer["region"] = "moon"
    with pytest.raises(ValueError):
        predict_one(bundle, customer)


def test_predict_one_custom_threshold(bundle, customer):
    result = predict_one(bundle, customer, threshold=0.99)
    assert result["will_churn"] is False
    assert result["threshold"] == 0.99


def test_predict_one_bad_threshold_rejected(bundle, customer):
    with pytest.raises(ValueError):
        predict_one(bundle, customer, threshold=0)


def test_risk_bands():
    assert risk_band(0.1) == "low"
    assert risk_band(0.5) == "medium"
    assert risk_band(0.9) == "high"


def test_predict_batch_adds_columns(bundle, frame):
    scored = predict_batch(bundle, frame[FEATURE_COLUMNS].head(20))
    assert len(scored) == 20
    for column in ["churn_probability", "will_churn", "risk_band"]:
        assert column in scored.columns
    assert scored["churn_probability"].between(0, 1).all()


def test_predict_batch_rejects_missing_column(bundle, frame):
    with pytest.raises(ValueError):
        predict_batch(bundle, frame.drop(columns=["region"]))


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        load_bundle(tmp_path / "nope.joblib")
