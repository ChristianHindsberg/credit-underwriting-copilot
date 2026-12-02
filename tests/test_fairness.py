"""Fairness tables on a small made-up scored test set."""

import numpy as np
import pandas as pd

from credit_copilot.fairness import fairness_groups, metrics_by_quarter


def scored_rows(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    probability = rng.uniform(0, 0.5, n)
    return pd.DataFrame(
        {
            "ctx_addr_state": rng.choice(["CA", "TX", "NY"], n),
            "ctx_issue_d": pd.to_datetime(rng.choice(["2015-07-01", "2015-11-01"], n)),
            "annual_inc": rng.uniform(20_000, 150_000, n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE"], n),
            "default": (rng.uniform(size=n) < probability).astype(int),
            "raw_score": probability,
            "pd": probability,
            "band": np.where(probability < 0.12, "Approve", "Review"),
        }
    )


def test_fairness_groups_has_one_row_per_group():
    groups = fairness_groups(scored_rows())
    assert groups["group_type"].value_counts().to_dict() == {
        "income_quintile": 5,
        "state": 3,
        "home_ownership": 2,
    }
    for _, part in groups.groupby("group_type"):
        assert abs(part["share"].sum() - 1) < 1e-9
    gap = groups["mean_pd"] - groups["default_rate"]
    assert np.allclose(groups["calibration_gap"], gap)
    assert groups["approval_rate"].between(0, 1).all()


def test_metrics_by_quarter_labels_samples():
    quarters = metrics_by_quarter({"test": scored_rows()})
    assert list(quarters["quarter"]) == ["2015Q3", "2015Q4"]
    assert set(quarters["sample"]) == {"test"}
    assert quarters["roc_auc"].between(0.5, 1).all()
