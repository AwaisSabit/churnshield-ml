import pytest

from churnshield.validation import validate_customer, validate_frame


def test_valid_customer_passes(customer):
    cleaned = validate_customer(customer)
    assert cleaned["contract_type"] == "month-to-month"
    assert cleaned["tenure_months"] == 4.0


def test_customer_category_case_is_normalised(customer):
    customer["region"] = "Central"
    assert validate_customer(customer)["region"] == "central"


def test_customer_boolean_accepted(customer):
    customer["has_partner"] = True
    assert validate_customer(customer)["has_partner"] == 1


def test_customer_missing_field_rejected(customer):
    del customer["region"]
    with pytest.raises(ValueError, match="missing fields"):
        validate_customer(customer)


def test_customer_unknown_category_rejected(customer):
    customer["contract_type"] = "weekly"
    with pytest.raises(ValueError, match="contract_type"):
        validate_customer(customer)


def test_customer_out_of_range_rejected(customer):
    customer["tenure_months"] = 500
    with pytest.raises(ValueError, match="tenure_months"):
        validate_customer(customer)


def test_customer_non_numeric_rejected(customer):
    customer["monthly_charges"] = "lots"
    with pytest.raises(ValueError, match="monthly_charges"):
        validate_customer(customer)


def test_customer_bad_boolean_rejected(customer):
    customer["senior_citizen"] = 7
    with pytest.raises(ValueError, match="senior_citizen"):
        validate_customer(customer)


def test_customer_must_be_object():
    with pytest.raises(ValueError):
        validate_customer(["not", "a", "dict"])


def test_frame_missing_values_rejected(frame):
    broken = frame.copy()
    broken.loc[0, "usage_gb"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_frame(broken)


def test_frame_bad_target_rejected(frame):
    broken = frame.copy()
    broken.loc[0, "churn"] = 3
    with pytest.raises(ValueError, match="churn"):
        validate_frame(broken)


def test_frame_unknown_category_rejected(frame):
    broken = frame.copy()
    broken.loc[0, "region"] = "moon"
    with pytest.raises(ValueError, match="region"):
        validate_frame(broken)


def test_empty_frame_rejected(frame):
    with pytest.raises(ValueError, match="empty"):
        validate_frame(frame.iloc[0:0])
