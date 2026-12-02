"""Every saved model loads on this machine and scores the three sample applicants.

The validation checks also need the prepared data and the saved validation scores, copied from
Drive into data/processed/ (loans.parquet and candidates/<model>_valid.npy). Without them they
are skipped. They never read the test split."""

import csv
import math
from functools import cache

import numpy as np
import pandas as pd
import pytest

from credit_copilot import pipeline, prepare_data, settings
from credit_copilot.decide import ROOT, load_config
from credit_copilot.explain import REASON_CODES
from credit_copilot.train import APPROVE_MAX_DEFAULT_RATE, choose_model

SAMPLES = ROOT / "sample_applicants.csv"
LEADERBOARD = ROOT / "reports" / "leaderboard.csv"
DATA_FILE = ROOT / "data" / "processed" / "loans.parquet"
SAVED_SCORES = ROOT / "data" / "processed" / "candidates"


def sample_applicants():
    with open(SAMPLES, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("model_id", settings.model_ids())
def test_model_scores_the_sample_applicants(model_id):
    for applicant in sample_applicants():
        result = pipeline.score_applicant(
            applicant, use_llm=False, model_id=model_id, active=settings.default_settings()
        )
        assert 0 <= result["default_probability"] <= 1
        assert result["model_id"] == model_id
        # Each "Load example" button lands in its own band whichever model is picked.
        assert result["band"] == applicant["example_band"]
        # top_reasons works for this architecture and only uses known reason codes.
        assert len(result["reasons"]) <= 3
        codes = {r["code"] for r in REASON_CODES.values()}
        assert all(r["code"] in codes and r["impact"] > 0 for r in result["reasons"])


def test_app_path_matches_training_path_for_the_default_model():
    """The samples' model_probability came from the parquet table in evaluate.py; the app
    rebuilds the features from the raw fields with build_features. Both must agree."""
    for applicant in sample_applicants():
        result = pipeline.score_applicant(applicant, use_llm=False)
        assert result["default_probability"] == pytest.approx(
            float(applicant["model_probability"]), abs=6e-4
        )
        assert result["band"] == applicant["example_band"]


def test_default_model_and_reason_follow_from_the_leaderboard():
    """index.json's default and choice_reason are exactly what choose_model gives for the
    saved leaderboard, so every number in the reason (PR AUC, paired gap, Brier) matches it."""
    board = pd.read_csv(LEADERBOARD).sort_values("val_pr_auc", ascending=False)
    default, reason = choose_model(board)
    index = settings.model_index()
    assert index["default"] == default
    assert index["choice_reason"] == reason
    assert "PR AUC" in reason and "Brier" in reason


def test_thresholds_agree_everywhere_and_are_rounded_down():
    index = settings.model_index()
    for entry in index["models"]:
        _, _, metadata = pipeline.load_model(entry["model_id"])
        assert entry["thresholds"] == metadata["thresholds"]
        cut = metadata["thresholds"]["approve_below"]
        assert cut == math.floor(cut * 1e4) / 1e4
    default_cuts = pipeline.load_model(index["default"])[2]["thresholds"]
    assert load_config()["bands"]["decline_above"] == default_cuts["decline_above"]


@cache
def validation_rows():
    """The validation split as the app would receive it: raw fields and a "YYYY-MM-DD" date."""
    table = pd.read_parquet(DATA_FILE, filters=[("split", "==", "valid")])
    raw = pd.DataFrame(
        {col: table["raw_" + col] for col in prepare_data.ALLOWED_COLUMNS}
    )
    raw["issue_d"] = table["ctx_issue_d"].dt.strftime("%Y-%m-%d")
    return raw, table["default"].to_numpy()


@pytest.mark.skipif(not DATA_FILE.exists(), reason="no data/processed/loans.parquet")
@pytest.mark.parametrize("model_id", settings.model_ids())
def test_app_path_reproduces_the_saved_validation_scores(model_id):
    """The app's path (raw fields -> build_features -> set_categories -> model) must give the
    validation scores the model was compared and calibrated on. This caught the float32 bug."""
    scores_file = SAVED_SCORES / f"{model_id}_valid.npy"
    if not scores_file.exists():
        pytest.skip(f"no saved validation scores {scores_file.name}")
    raw, y = validation_rows()
    features = prepare_data.build_features(raw)
    assert all(
        features[col].dtype == "float64" for col in prepare_data.NUMERIC_FEATURES
    )
    model, calibrator, metadata = pipeline.load_model(model_id)
    X = prepare_data.set_categories(features, metadata["categories"])
    scores = model.predict_proba(X)[:, 1]
    assert np.allclose(scores, np.load(scores_file), rtol=0, atol=1e-6)
    # And the approve cut keeps the approved default rate on validation at or below 8%.
    approved = calibrator.predict(scores) < metadata["thresholds"]["approve_below"]
    assert y[approved].mean() <= APPROVE_MAX_DEFAULT_RATE
