"""Leakage checks and basic checks for the data preparation."""

import pandas as pd
import pytest

from credit_copilot import prepare_data
from credit_copilot.prepare_data import (
    BANNED_COLUMNS,
    EXCLUDED_COLUMNS,
    FEATURES,
    build_features,
    check_no_banned_columns,
    is_banned,
    split_by_time,
)

APPLICANT = {
    "loan_amnt": 10000,
    "term": " 36 months",
    "emp_length": "10+ years",
    "home_ownership": "RENT",
    "annual_inc": 50000,
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "dti": 20.5,
    "delinq_2yrs": 0,
    "fico_range_low": 690,
    "fico_range_high": 694,
    "earliest_cr_line": "Aug-2003",
    "inq_last_6mths": 1,
    "open_acc": 10,
    "pub_rec": 0,
    "revol_bal": 12000,
    "revol_util": 55.0,
    "total_acc": 20,
    "mort_acc": 1,
    "pub_rec_bankruptcies": 0,
    "application_type": "Individual",
    "issue_d": "2015-08-01",
}


def test_features_have_no_banned_or_excluded_columns():
    check_no_banned_columns(FEATURES)
    for column in FEATURES:
        assert not is_banned(column)
        assert column not in EXCLUDED_COLUMNS


def test_pricing_columns_are_never_features():
    for column in ["grade", "sub_grade", "int_rate", "installment"]:
        assert column not in FEATURES
        assert column not in prepare_data.ALLOWED_COLUMNS


@pytest.mark.parametrize(
    "column", BANNED_COLUMNS + ["hardship_flag", "settlement_amount", "grade"]
)
def test_check_catches_banned_columns(column):
    with pytest.raises(AssertionError):
        check_no_banned_columns(FEATURES + [column])


def test_build_features_for_one_applicant():
    features = build_features(pd.DataFrame([APPLICANT]))
    assert list(features.columns) == FEATURES
    row = features.iloc[0]
    assert row["term"] == 36
    assert row["emp_length"] == 10
    assert row["fico_score"] == 692
    assert row["loan_to_income"] == pytest.approx(0.2)
    assert row["credit_history_years"] == pytest.approx(12.0, abs=0.01)
    assert row["home_ownership"] == "RENT"


def test_text_values_are_cleaned():
    applicant = APPLICANT | {"revol_util": "45.2%", "emp_length": "< 1 year"}
    row = build_features(pd.DataFrame([applicant])).iloc[0]
    assert row["revol_util"] == pytest.approx(45.2)
    assert row["emp_length"] == 0


def test_split_is_out_of_time():
    loans = pd.DataFrame(
        {"issue_d": pd.to_datetime(["2013-05-01", "2015-06-01", "2015-07-01"])}
    )
    assert split_by_time(loans).tolist() == ["train", "valid", "test"]


def test_numbers_come_out_as_float64_from_int_and_float32_input():
    """float64 guard: whole numbers (int64) and float32 copies both become float64."""
    raw = pd.DataFrame([APPLICANT, APPLICANT])
    raw["loan_amnt"] = raw["loan_amnt"].astype("int64")
    raw["dti"] = raw["dti"].astype("float32")
    raw["revol_bal"] = raw["revol_bal"].astype("int32")
    features = build_features(raw)
    for col in prepare_data.NUMERIC_FEATURES:
        assert features[col].dtype == "float64", col
    assert features["loan_amnt"].iloc[0] == 10000.0
    assert features["dti"].iloc[0] == pytest.approx(20.5)


def test_unknown_categories_become_missing():
    features = build_features(pd.DataFrame([{**APPLICANT, "purpose": "spaceship"}]))
    categories = {col: ["X"] for col in prepare_data.CATEGORICAL_FEATURES}
    categories["purpose"] = ["DEBT_CONSOLIDATION"]
    fixed = prepare_data.set_categories(features, categories)
    assert pd.isna(fixed["purpose"].iloc[0])
    assert list(fixed["purpose"].cat.categories) == ["DEBT_CONSOLIDATION"]
