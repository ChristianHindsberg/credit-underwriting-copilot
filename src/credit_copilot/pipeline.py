"""The one entry point the app calls: raw applicant -> probability, band, reasons and text.

models/index.json lists the selectable models (the top 4) and the default. Each one lives in
models/<model_id>/ with model.joblib, calibrator.joblib, metadata.json and risk_curve.json. The
probability is calibrator.predict(model.predict_proba(X)[:, 1]) and the reasons come from
explain.top_reasons. Only adverse reasons (impact > 0) are kept, so there can be fewer than three.

The band cuts, override limits, default model and the LLM switch come from the manager's active
settings (settings.py): the approve cut is the model's risk_curve.json row for the chosen risk
appetite, which at the validated default (8%) is the same as metadata["thresholds"].
"""

import json
import math
from functools import cache

import joblib
import pandas as pd

from credit_copilot import explain, prepare_data, settings
from credit_copilot.decide import choose_band, missing_information
from credit_copilot.explain import display_value
from credit_copilot.llm_outputs import write_text


def find_model(model_id):
    """Return the index entry for model_id. Unknown ids raise ValueError."""
    index = settings.model_index()
    for entry in index["models"]:
        if entry["model_id"] == model_id:
            return entry
    known = ", ".join(entry["model_id"] for entry in index["models"])
    raise ValueError(f"Unknown model_id {model_id!r}. Available models: {known}")


@cache
def load_model(model_id):
    """Load one model's files from models/<model_id>/ once and keep them in memory."""
    folder = settings.MODELS_DIR / model_id
    model = joblib.load(folder / "model.joblib")
    calibrator = joblib.load(folder / "calibrator.joblib")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    return model, calibrator, metadata


def plain_value(value):
    """Turn numpy numbers and NaN into plain JSON-friendly values (numbers to 2 decimals)."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) or hasattr(value, "item"):
        return round(float(value), 2)
    return str(value)


def applicant_id(applicant):
    """The id as text: 7.0 -> "7", missing -> ""."""
    value = applicant.get("id")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def model_score(model_id, features_table):
    """Return (probability, reasons) from one saved model."""
    model, calibrator, metadata = load_model(model_id)
    X = prepare_data.set_categories(features_table, metadata["categories"])
    prepare_data.check_no_banned_columns(X.columns)
    raw_score = model.predict_proba(X)[:, 1]
    probability = float(calibrator.predict(raw_score)[0])
    return probability, explain.top_reasons(model, X, n=3)


def plain_reason(reason):
    """One reason as the result shows it, with its value in plain words."""
    value = plain_value(reason["value"])
    return {
        "code": reason["code"],
        "feature": reason["feature"],
        "label": reason["label"],
        "value": value,
        "display_value": display_value(reason["feature"], value),
        "sentence": reason["sentence"],
        "impact": round(float(reason["impact"]), 4),
    }


def score_applicant(applicant, use_llm=True, model_id=None, active=None):
    """Score one raw applicant dict with the chosen model and return the result dict.

    The active settings are read once per applicant, so a change in the control panel applies
    to the next score. use_llm=True still means templates only when the manager switched the
    LLM off. A batch passes its settings in `active`, so every row uses the same version.
    """
    if active is None:
        active = settings.load_settings()
    use_llm = use_llm and active["use_llm"]
    entry = find_model(model_id or active["default_model"])
    raw = pd.DataFrame([applicant]).reindex(
        columns=prepare_data.ALLOWED_COLUMNS + ["issue_d"]
    )
    features_table = prepare_data.build_features(raw)
    features = features_table.iloc[0].to_dict()

    probability, reasons = model_score(entry["model_id"], features_table)
    reasons = [plain_reason(r) for r in reasons]
    thresholds = settings.thresholds_for(entry["model_id"], active)
    limits = {
        "max_dti": active["max_dti"],
        "max_loan_to_income": active["max_loan_to_income"],
    }
    band, rule_fired, overrides = choose_band(probability, features, thresholds, limits)
    return {
        "applicant_id": applicant_id(applicant),
        "model_id": entry["model_id"],
        "model_name": entry["display_name"],
        "default_probability": round(probability, 3),
        "band": band,
        "rule_fired": rule_fired,
        "overrides": overrides,
        "reasons": reasons,
        "missing_info": missing_information(features, reasons),
        "text": write_text(band, probability, reasons, use_llm=use_llm),
        "settings_version": active["version"],
        "risk_appetite": active["risk_appetite"],
        "approve_cut": thresholds["approve_below"],
        "decline_cut": thresholds["decline_above"],
    }


def score_batch(rows, use_llm=True, model_id=None):
    """Score a list of raw applicant dicts with the same model and the same settings version."""
    active = settings.load_settings()
    return [
        score_applicant(row, use_llm=use_llm, model_id=model_id, active=active)
        for row in rows
    ]
