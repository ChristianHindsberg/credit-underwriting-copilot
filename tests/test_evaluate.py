"""Evaluation helpers on small made-up examples (no data or saved models needed)."""

import numpy as np
import pandas as pd

from credit_copilot.evaluate import (
    approval_curve,
    assign_bands,
    band_summary,
    pick_sample_applicants,
)
from credit_copilot.prepare_data import ALLOWED_COLUMNS

THRESHOLDS = {"approve_below": 0.1, "decline_above": 0.4}


def test_bands_follow_the_two_cuts():
    probability = np.array([0.05, 0.0999, 0.1, 0.4, 0.41])
    bands = assign_bands(probability, THRESHOLDS)
    # Approve strictly below the approve cut, Decline strictly above the decline cut.
    assert list(bands) == ["Approve", "Approve", "Review", "Review", "Decline"]


def test_band_summary_counts_and_default_rates():
    probability = np.array([0.05, 0.05, 0.2, 0.2, 0.5])
    y = np.array([0, 1, 0, 0, 1])
    table = band_summary(probability, y, THRESHOLDS)
    assert list(table.index) == ["Approve", "Review", "Decline"]
    assert list(table["applicants"]) == [2, 2, 1]
    assert list(table["default_rate"]) == [0.5, 0.0, 1.0]
    assert table["share"].sum() == 1


def test_approval_curve_approves_the_safest_first():
    probability = np.array([0.3, 0.1, 0.2])
    y = np.array([1, 0, 1])
    approval_rate, bad_rate = approval_curve(probability, y)
    assert list(approval_rate) == [1 / 3, 2 / 3, 1]
    assert list(bad_rate) == [0, 0.5, 2 / 3]


def test_sample_applicants_give_one_clean_row_per_band():
    rows = 30
    probability = np.repeat([0.05, 0.2, 0.6], 10)
    y = np.tile([0, 1], 15)
    table = pd.DataFrame(
        {
            "ctx_id": np.arange(rows),
            "ctx_issue_d": pd.to_datetime(["2015-08-01"] * rows),
            "annual_inc": 50000.0,
            "dti": 20.0,
            "loan_to_income": 0.2,
        }
    )
    for col in ALLOWED_COLUMNS:
        table["raw_" + col] = "x"
    samples = pick_sample_applicants(table, probability, y, THRESHOLDS)
    assert list(samples["example_band"]) == ["Approve", "Review", "Decline"]
    assert list(assign_bands(samples["model_probability"], THRESHOLDS)) == [
        "Approve",
        "Review",
        "Decline",
    ]
    # The Approve example repaid and the Decline example defaulted.
    assert samples["default"].iloc[0] == 0
    assert samples["default"].iloc[2] == 1
    assert list(samples["issue_d"]) == ["2015-08-01"] * 3
