"""Reason codes on tiny made-up models (no data or saved models needed)."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from credit_copilot.explain import (
    REASON_CODES,
    display_value,
    feature_impacts,
    top_reasons,
)
from credit_copilot.prepare_data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    set_categories,
)
from credit_copilot.train import linear_preprocessing, reference_values

CATEGORIES = {col: ["A", "B"] for col in CATEGORICAL_FEATURES}


def toy_data(rows=600):
    """Random applicants where only a high dti makes default more likely."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {col: rng.normal(size=rows) for col in NUMERIC_FEATURES}, dtype="float64"
    )
    for col in CATEGORICAL_FEATURES:
        table[col] = rng.choice(["A", "B"], size=rows)
    y = (table["dti"] + rng.normal(scale=0.5, size=rows) > 0.5).astype(int)
    return set_categories(table[FEATURES], CATEGORIES), y


def test_every_feature_has_its_own_reason_code():
    assert set(REASON_CODES) == set(FEATURES)
    codes = [entry["code"] for entry in REASON_CODES.values()]
    assert len(set(codes)) == len(codes)


def test_tree_reasons_are_adverse_and_lead_with_the_risky_feature():
    X, y = toy_data()
    model = LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    risky = X[X["dti"] == X["dti"].max()]
    reasons = top_reasons(model, risky, n=3)
    assert 1 <= len(reasons) <= 3
    assert reasons[0]["feature"] == "dti"
    assert reasons[0]["code"] == REASON_CODES["dti"]["code"]
    assert all(r["impact"] > 0 for r in reasons)
    impacts = [r["impact"] for r in reasons]
    assert impacts == sorted(impacts, reverse=True)


def test_tree_impacts_add_up_to_the_raw_log_odds():
    X, y = toy_data()
    model = LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    rows = X.head(5)
    impacts = feature_impacts(model, rows)
    log_odds = model.predict_proba(rows, raw_score=True)
    # SHAP values plus one shared base value give the model's own score.
    base_values = log_odds - impacts.sum(axis=1)
    assert np.allclose(base_values, base_values[0])


def test_linear_model_reasons_measure_against_the_typical_applicant():
    X, y = toy_data()
    model = make_pipeline(linear_preprocessing(), LogisticRegression(max_iter=500))
    model.fit(X, y)
    model.reference_values_ = reference_values(X)
    typical = set_categories(pd.DataFrame([model.reference_values_]), CATEGORIES)
    # The typical applicant has no reasons: every feature already equals the reference.
    assert top_reasons(model, typical[FEATURES]) == []
    risky = typical.copy()
    risky["dti"] = 3.0
    reasons = top_reasons(model, risky[FEATURES])
    assert [r["feature"] for r in reasons] == ["dti"]
    assert reasons[0]["value"] == 3.0


# One readable example per feature: (raw value, what people and the LLM see).
DISPLAY_EXAMPLES = {
    "loan_amnt": (15000.0, "$15,000"),
    "term": (36.0, "36 months"),
    "emp_length": (10.0, "10+ years"),
    "annual_inc": (42000.0, "$42,000"),
    "dti": (18.42, "18.4%"),
    "delinq_2yrs": (2.0, "2"),
    "fico_score": (687.0, "687"),
    "credit_history_years": (48.75, "48.8 years"),
    "inq_last_6mths": (1.0, "1"),
    "open_acc": (11.0, "11"),
    "pub_rec": (0.0, "0"),
    "revol_bal": (13542.0, "$13,542"),
    "revol_util": (55.3, "55.3%"),
    "total_acc": (24.0, "24"),
    "mort_acc": (1.0, "1"),
    "pub_rec_bankruptcies": (0.0, "0"),
    "loan_to_income": (0.5, "0.50 (50% of annual income)"),
    "home_ownership": ("RENT", "renting"),
    "verification_status": ("SOURCE VERIFIED", "source verified"),
    "purpose": ("DEBT_CONSOLIDATION", "debt consolidation"),
    "application_type": ("INDIVIDUAL", "individual"),
}


def test_every_reason_code_has_a_readable_display_value():
    assert set(DISPLAY_EXAMPLES) == set(REASON_CODES)
    for feature, (value, shown) in DISPLAY_EXAMPLES.items():
        assert display_value(feature, value) == shown, feature
        assert display_value(feature, None) == "not given", feature


def test_employment_length_and_housing_in_plain_words():
    assert display_value("emp_length", 0.0) == "less than 1 year"
    assert display_value("emp_length", 1.0) == "1 year"
    assert display_value("emp_length", 4.0) == "4 years"
    assert display_value("home_ownership", "OWN") == "owns the home"
    assert display_value("home_ownership", "MORTGAGE") == "paying a mortgage"
    assert display_value("credit_history_years", float("nan")) == "not given"


@pytest.mark.parametrize(
    "feature, value, shown",
    [
        ("annual_inc", -3.0, "-$3"),
        ("revol_bal", float("inf"), "not given"),
        ("dti", float("-inf"), "not given"),
        ("emp_length", 9.6, "10+ years"),
        ("emp_length", 12.0, "10+ years"),
        ("fico_score", "abc", "not given"),
        ("loan_amnt", "", "not given"),
        ("home_ownership", "NONE", "other housing"),
        ("home_ownership", "ANY", "other housing"),
        ("home_ownership", "OTHER", "other housing"),
    ],
)
def test_display_value_odd_inputs(feature, value, shown):
    assert display_value(feature, value) == shown
