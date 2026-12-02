"""The committed risk curves for the manager panel (reads models/*/risk_curve.json, no data needed)."""

import json
from itertools import pairwise
from pathlib import Path

import pytest

from credit_copilot.risk_curve import DECLINE_CUTS, TARGETS, cut_for_target

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "models" / "index.json").read_text())
MODEL_IDS = [entry["model_id"] for entry in INDEX["models"]]
SAVED_APPROVE_CUTS = {
    "lightgbm": 0.1268,
    "xgboost": 0.1334,
    "catboost": 0.1266,
    "mlp": 0.1272,
}


def load_curve(model_id):
    return json.loads((ROOT / "models" / model_id / "risk_curve.json").read_text())


def load_metadata(model_id):
    return json.loads((ROOT / "models" / model_id / "metadata.json").read_text())


def test_every_saved_model_has_a_curve():
    assert sorted(MODEL_IDS) == sorted(SAVED_APPROVE_CUTS)
    for model_id in MODEL_IDS:
        curve = load_curve(model_id)
        assert curve["model_id"] == model_id
        assert curve["source"] == "validation only"
        assert curve["validation_rows"] == load_metadata(model_id)["validation_rows"]
        assert [r["target_max_default_rate"] for r in curve["approve_rows"]] == TARGETS
        assert [r["decline_above"] for r in curve["decline_rows"]] == DECLINE_CUTS


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_looser_target_never_approves_less(model_id):
    rows = load_curve(model_id)["approve_rows"]
    for stricter, looser in pairwise(rows):
        assert looser["approve_below"] >= stricter["approve_below"]
        assert looser["approval_share"] >= stricter["approval_share"]
    for row in rows:
        assert row["approved_default_rate"] <= row["target_max_default_rate"]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_higher_decline_cut_never_declines_more(model_id):
    rows = load_curve(model_id)["decline_rows"]
    for lower, higher in pairwise(rows):
        assert higher["decline_share"] <= lower["decline_share"]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_8_percent_row_is_the_saved_approve_cut(model_id):
    curve = load_curve(model_id)
    thresholds = load_metadata(model_id)["thresholds"]
    assert curve["default_thresholds"] == thresholds
    assert cut_for_target(curve, 0.08)["approve_below"] == thresholds["approve_below"]
    assert thresholds["approve_below"] == SAVED_APPROVE_CUTS[model_id]


def test_cut_for_target_edges():
    curve = load_curve("lightgbm")
    rows = curve["approve_rows"]
    # Below the smallest step: the strictest row. Above the largest: the loosest row.
    assert cut_for_target(curve, 0.01) == rows[0]
    assert cut_for_target(curve, 0.30) == rows[-1]
    # On a step and between steps: the nearest step at or below.
    assert cut_for_target(curve, 0.05)["target_max_default_rate"] == 0.05
    assert cut_for_target(curve, 0.0549)["target_max_default_rate"] == 0.05
    assert cut_for_target(curve, 0.12)["target_max_default_rate"] == 0.12
