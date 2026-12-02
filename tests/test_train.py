"""Model-choice rules on small made-up examples (no data or saved models needed)."""

import numpy as np
import pandas as pd

from credit_copilot.train import (
    APPROVE_MAX_DEFAULT_RATE,
    ARCHITECTURE,
    choose_model,
    choose_thresholds,
    select_top_models,
)


def test_approve_cut_keeps_approved_default_rate_at_most_8_percent():
    # Isotonic-style probabilities: a few levels, each with many tied loans.
    rng = np.random.default_rng(0)
    levels = np.array([0.031234, 0.062345, 0.091236, 0.126749, 0.2, 0.45])
    probability = np.repeat(levels, 2000)
    y = (rng.random(len(probability)) < probability).astype(int)
    cut = choose_thresholds(probability, y)["approve_below"]
    approved = probability < cut
    assert approved.any()
    assert y[approved].mean() <= APPROVE_MAX_DEFAULT_RATE
    # The cut never rounds up past a level: every loan at the cut's level stays out of Approve.
    assert cut == np.floor(cut * 1e4) / 1e4


def toy_leaderboard():
    return pd.DataFrame(
        {
            "model": ["xgboost", "catboost", "lightgbm", "mlp", "logistic"],
            "val_pr_auc": [0.3952, 0.3950, 0.3948, 0.3813, 0.3783],
            "val_pr_auc_low": [0.390, 0.390, 0.389, 0.376, 0.374],
            "val_pr_auc_high": [0.400, 0.400, 0.400, 0.386, 0.383],
            "val_brier": [0.146165, 0.146217, 0.146162, 0.1485, 0.1485],
            "gap_to_best_low": [0.0, -0.001, -0.0003, 0.012, 0.015],
            "gap_to_best_high": [0.0, 0.001, 0.001, 0.016, 0.019],
        }
    )


def test_choose_model_prefers_simplest_model_within_noise():
    model, reason = choose_model(toy_leaderboard())
    assert model == "lightgbm"  # tied with xgboost and catboost, and simpler
    assert "Brier" in reason


def test_choose_model_keeps_the_best_when_it_wins_beyond_noise():
    board = toy_leaderboard()
    board["gap_to_best_low"] = [0.0, 0.001, 0.001, 0.012, 0.015]
    assert choose_model(board)[0] == "xgboost"


def test_top_models_are_the_best_four_with_two_architectures():
    top = select_top_models(toy_leaderboard())
    assert list(top["model"]) == ["xgboost", "catboost", "lightgbm", "mlp"]
    assert top["model"].map(ARCHITECTURE).nunique() >= 2
