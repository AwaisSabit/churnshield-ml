import pandas as pd
import pytest

from churnshield.data import generate_synthetic, load_csv, split_data
from churnshield.schema import ALL_COLUMNS, FEATURE_COLUMNS


def test_generated_shape_and_columns(frame):
    assert frame.shape == (2000, len(ALL_COLUMNS))
    assert list(frame.columns) == ALL_COLUMNS


def test_generation_is_deterministic():
    first = generate_synthetic(500, random_state=3)
    second = generate_synthetic(500, random_state=3)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_gives_different_data():
    first = generate_synthetic(500, random_state=3)
    second = generate_synthetic(500, random_state=4)
    assert not first.equals(second)


def test_too_few_samples_rejected():
    with pytest.raises(ValueError):
        generate_synthetic(50)


def test_churn_rate_is_plausible(frame):
    assert 0.15 < frame["churn"].mean() < 0.65


def test_no_missing_values(frame):
    assert not frame.isna().any().any()


def test_categories_stay_in_schema(frame):
    assert set(frame["contract_type"]) <= {"month-to-month", "one-year", "two-year"}
    assert set(frame["internet_service"]) <= {"fiber", "dsl", "none"}


def test_month_to_month_churns_more_than_two_year(frame):
    rates = frame.groupby("contract_type")["churn"].mean()
    assert rates["month-to-month"] > rates["two-year"]


def test_split_sizes_and_columns(frame):
    x_train, x_test, y_train, y_test = split_data(frame, test_size=0.25, random_state=1)
    assert len(x_train) == 1500 and len(x_test) == 500
    assert list(x_train.columns) == FEATURE_COLUMNS
    assert len(y_train) == 1500 and len(y_test) == 500


def test_split_is_stratified(frame):
    _, _, y_train, y_test = split_data(frame, test_size=0.25, random_state=1)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_load_csv_round_trip(frame, tmp_path):
    path = tmp_path / "customers.csv"
    frame.to_csv(path, index=False)
    loaded = load_csv(path)
    assert loaded.shape == frame.shape


def test_load_csv_missing_column_rejected(frame, tmp_path):
    path = tmp_path / "bad.csv"
    frame.drop(columns=["region"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_csv(path)
