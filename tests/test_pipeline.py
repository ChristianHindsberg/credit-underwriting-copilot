"""Decision rules and the pipeline result shape, with the LLM mocked."""

import json
import re
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from credit_copilot import llm_outputs, pipeline, prepare_data, settings
from credit_copilot.decide import choose_band, missing_information

THRESHOLDS = {"approve_below": 0.10, "decline_above": 0.42}
LIMITS = {"max_dti": 45, "max_loan_to_income": 0.5}
GOOD_FEATURES = {"annual_inc": 80000, "dti": 15, "loan_to_income": 0.2, "loan_amnt": 16000,
                 "fico_score": 720, "term": 36}  # fmt: skip

APPROVE_LIKE = {
    "id": 7, "loan_amnt": 10000, "term": " 36 months", "emp_length": "5 years",
    "home_ownership": "RENT", "annual_inc": 100000, "verification_status": "Verified",
    "purpose": "debt_consolidation", "dti": 8, "delinq_2yrs": 0, "fico_range_low": 775,
    "fico_range_high": 779, "earliest_cr_line": "Jan-2000", "inq_last_6mths": 0, "open_acc": 10,
    "pub_rec": 0, "revol_bal": 5000, "revol_util": 20, "total_acc": 20, "mort_acc": 1,
    "pub_rec_bankruptcies": 0, "application_type": "Individual", "issue_d": "2015-06-01",
}  # fmt: skip
REVIEW_LIKE = {**APPROVE_LIKE, "fico_range_low": 688, "fico_range_high": 692, "dti": 22,
               "annual_inc": 40000}  # fmt: skip
DECLINE_LIKE = {**APPROVE_LIKE, "fico_range_low": 658, "fico_range_high": 662, "dti": 35,
                "annual_inc": 25000}  # fmt: skip


@pytest.mark.parametrize(
    "probability, band",
    [(0.05, "Approve"), (0.0999, "Approve"), (0.10, "Review"), (0.30, "Review"),
     (0.42, "Review"), (0.4201, "Decline"), (0.90, "Decline")],
)  # fmt: skip
def test_choose_band_boundaries(probability, band):
    chosen, rule, overrides = choose_band(
        probability, GOOD_FEATURES, THRESHOLDS, LIMITS
    )
    assert chosen == band
    assert overrides == []
    assert f"{probability:.4f}" in rule
    assert "0.1000" in rule or "0.4200" in rule


def test_rule_text_never_shows_probability_equal_to_cut():
    # 0.12676 rounds to 0.1268 at 4 decimals, which would look like it is not below the cut.
    thresholds = {"approve_below": 0.1268, "decline_above": 0.40}
    band, rule, _ = choose_band(0.12676, GOOD_FEATURES, thresholds, LIMITS)
    assert band == "Approve"
    assert rule == "Probability 0.12676 is below the approve cut 0.1268"


@pytest.mark.parametrize(
    "change, words",
    [
        ({"annual_inc": 0}, "income"),
        ({"annual_inc": float("nan")}, "income"),
        ({"dti": 45.5}, "DTI"),
        ({"loan_to_income": 0.6}, "Loan-to-income"),
        ({"loan_amnt": float("nan")}, "invalid"),
        ({"fico_score": float("nan")}, "invalid"),
        ({"dti": float("nan")}, "DTI is missing"),
        ({"term": float("nan")}, "term is missing"),
        ({"fico_score": 900}, "outside 300 to 850"),
        ({"fico_score": 250}, "outside 300 to 850"),
        ({"dti": -3}, "DTI is negative"),
    ],
)
def test_each_override_forces_review(change, words):
    for probability in [0.01, 0.9]:
        features = {**GOOD_FEATURES, **change}
        band, rule, overrides = choose_band(probability, features, THRESHOLDS, LIMITS)
        assert band == "Review"
        assert len(overrides) == 1 and words in overrides[0]
        assert rule.startswith("Sent to Review by override")


def test_values_at_the_limits_are_not_overrides():
    features = {**GOOD_FEATURES, "dti": 45, "loan_to_income": 0.5}
    assert choose_band(0.05, features, THRESHOLDS, LIMITS)[0] == "Approve"


@pytest.fixture
def mocked_llm(monkeypatch):
    """Fake LLM answers in the right JSON shape for each kind of text."""

    def fake_call(prompt):
        if '"opening"' in prompt:
            # One neutral advice entry for each reason code listed in the prompt.
            codes = re.findall(r"\((R\d+)\): ", prompt)
            advice = {
                code: "We would be glad to review a new application." for code in codes
            }
            reply = {
                "opening": "We cannot approve the loan.",
                "advice": advice,
                "closing": "Thank you.",
            }
        else:
            reply = {"paragraphs": ["The file needs a closer look."]}
        return json.dumps(reply), "fake/model"

    monkeypatch.setattr(llm_outputs, "call_llm", fake_call)
    monkeypatch.setattr(llm_outputs, "open_cache", dict)
    monkeypatch.setattr(llm_outputs, "start_tracing", lambda: None)


# Scores for the fake model: by credit score, one per band (LightGBM's cuts are 0.1268 and 0.40).
FAKE_SCORE_BY_FICO = {777.0: 0.05, 690.0: 0.2, 660.0: 0.6}


@pytest.fixture
def fake_scores(monkeypatch):
    """Replace the saved model with a fixed score per applicant and one adverse reason (dti)."""

    def fake_model_score(model_id, features_table):
        features = features_table.iloc[0]
        probability = FAKE_SCORE_BY_FICO.get(features["fico_score"], 0.3)
        reason = {"code": "R05", "feature": "dti", "label": "Debt-to-income ratio",
                  "value": features["dti"], "sentence": "The debt-to-income ratio raised "
                  "the estimated risk.", "impact": 0.2}  # fmt: skip
        return probability, [reason]

    monkeypatch.setattr(pipeline, "model_score", fake_model_score)


@pytest.mark.parametrize(
    "applicant, band, kind",
    [
        (APPROVE_LIKE, "Approve", "approval_note"),
        (REVIEW_LIKE, "Review", "underwriter_memo"),
        (DECLINE_LIKE, "Decline", "decline_letter"),
    ],
)
@pytest.mark.usefixtures("mocked_llm", "fake_scores")
def test_score_applicant_result_shape(applicant, band, kind):
    result = pipeline.score_applicant(applicant)
    assert set(result) == {"applicant_id", "model_id", "model_name", "default_probability",
                           "band", "rule_fired", "overrides", "reasons", "missing_info",
                           "text", "settings_version", "risk_appetite", "approve_cut",
                           "decline_cut"}  # fmt: skip
    assert result["missing_info"] == []
    assert result["applicant_id"] == "7"
    assert 0 <= result["default_probability"] <= 1
    assert result["band"] == band
    assert isinstance(result["rule_fired"], str) and result["overrides"] == []
    for reason in result["reasons"]:
        assert set(reason) == {
            "code",
            "feature",
            "label",
            "value",
            "display_value",
            "sentence",
            "impact",
        }
    assert set(result["text"]) == {"kind", "body", "source", "provider"}
    assert result["text"]["kind"] == kind
    assert result["text"]["source"] == "llm"
    json.dumps(result)  # the API must be able to send it as JSON


@pytest.mark.usefixtures("mocked_llm", "fake_scores")
def test_score_batch_without_llm():
    results = pipeline.score_batch(
        [APPROVE_LIKE, {**APPROVE_LIKE, "annual_inc": 0}], use_llm=False
    )
    assert [r["text"]["source"] for r in results] == ["template", "template"]
    assert results[1]["band"] == "Review" and results[1]["overrides"]


FAKE_REASONS = [
    {"code": "R05", "feature": "dti", "label": "Debt-to-income ratio", "value": 8.0,
     "sentence": "Debt payments are high relative to income.", "impact": 0.2},
]  # fmt: skip
CATEGORIES = {"home_ownership": ["RENT"], "verification_status": ["VERIFIED"],
              "purpose": ["DEBT_CONSOLIDATION"], "application_type": ["INDIVIDUAL"]}  # fmt: skip


class RecordingModel:
    """Stands in for a saved model; returns a fixed score and records its columns."""

    seen_columns = None

    def __init__(self, score):
        self.score = score

    def predict_proba(self, X):
        RecordingModel.seen_columns = list(X.columns)
        return np.array([[1 - self.score, self.score]])


class IdentityCalibrator:
    def predict(self, scores):
        return scores


def write_model(models_dir, model_id, display_name, score, approve_below):
    folder = models_dir / model_id
    folder.mkdir(parents=True)
    joblib.dump(RecordingModel(score), folder / "model.joblib")
    joblib.dump(IdentityCalibrator(), folder / "calibrator.joblib")
    metadata = {"model_id": model_id, "display_name": display_name,
                "categories": CATEGORIES}  # fmt: skip
    (folder / "metadata.json").write_text(json.dumps(metadata))
    # A one-row risk curve: the same approve cut at every risk appetite.
    row = {"target_max_default_rate": 0.04, "approve_below": approve_below}
    (folder / "risk_curve.json").write_text(json.dumps({"approve_rows": [row]}))
    return {
        "model_id": model_id,
        "display_name": display_name,
        "architecture": model_id,
    }


@pytest.fixture
def fake_models(mocked_llm, monkeypatch, tmp_path):
    """Two saved models in a temporary models folder, with their own approve cuts."""
    models_dir = tmp_path / "models"
    entries = [
        write_model(models_dir, "lightgbm", "LightGBM", 0.3, 0.2),
        write_model(models_dir, "logreg", "Logistic regression", 0.3, 0.35),
    ]
    index = {"default": "lightgbm", "models": entries}
    (models_dir / "index.json").write_text(json.dumps(index))
    monkeypatch.setattr(settings, "MODELS_DIR", models_dir)
    fake_explain = SimpleNamespace(top_reasons=lambda model, X, n: FAKE_REASONS)
    monkeypatch.setattr(pipeline, "explain", fake_explain)
    pipeline.load_model.cache_clear()
    yield index
    pipeline.load_model.cache_clear()


@pytest.mark.usefixtures("fake_models")
def test_default_and_chosen_model_use_their_own_thresholds():
    default = pipeline.score_applicant(APPROVE_LIKE, use_llm=False)
    assert default["model_id"] == "lightgbm" and default["model_name"] == "LightGBM"
    # Same probability 0.3, but each model has its own approve cut from risk_curve.json.
    assert default["band"] == "Review"
    chosen = pipeline.score_applicant(APPROVE_LIKE, use_llm=False, model_id="logreg")
    assert chosen["model_id"] == "logreg" and chosen["band"] == "Approve"
    batch = pipeline.score_batch([APPROVE_LIKE], use_llm=False, model_id="logreg")
    assert batch[0]["model_name"] == "Logistic regression"


@pytest.mark.usefixtures("fake_models")
def test_each_model_is_loaded_once():
    pipeline.score_applicant(APPROVE_LIKE, use_llm=False, model_id="logreg")
    pipeline.score_applicant(APPROVE_LIKE, use_llm=False, model_id="logreg")
    assert pipeline.load_model.cache_info().misses == 1


@pytest.mark.usefixtures("fake_models")
def test_unknown_model_id_raises():
    with pytest.raises(ValueError, match="Unknown model_id 'xgboost'"):
        pipeline.score_applicant(APPROVE_LIKE, use_llm=False, model_id="xgboost")


@pytest.mark.usefixtures("fake_models")
def test_banned_columns_never_reach_the_model():
    leaky = {**APPROVE_LIKE, "total_pymnt": 12000, "recoveries": 0, "int_rate": 13.5,
             "grade": "C", "addr_state": "CA", "hardship_flag": "N"}  # fmt: skip

    result = pipeline.score_applicant(leaky, use_llm=False)

    assert result["default_probability"] == 0.3
    assert [r["feature"] for r in result["reasons"]] == ["dti"]
    assert result["reasons"][0]["value"] == 8.0
    assert result["reasons"][0]["display_value"] == "8.0%"
    assert RecordingModel.seen_columns == prepare_data.FEATURES
    prepare_data.check_no_banned_columns(RecordingModel.seen_columns)
    with pytest.raises(AssertionError):
        prepare_data.check_no_banned_columns(
            RecordingModel.seen_columns + ["total_pymnt"]
        )


@pytest.mark.parametrize(
    "raw_id, expected",
    [(7, "7"), (7.0, "7"), (7.5, "7.5"), (float("nan"), ""), (None, ""),
     ("manual-20261127", "manual-20261127")],
)  # fmt: skip
def test_applicant_id(raw_id, expected):
    assert pipeline.applicant_id({"id": raw_id}) == expected
    assert pipeline.applicant_id({}) == ""


@pytest.mark.usefixtures("mocked_llm", "fake_scores")
def test_junk_applicant_goes_to_review():
    result = pipeline.score_applicant({"id": float("nan")}, use_llm=False)
    assert result["band"] == "Review" and result["applicant_id"] == ""
    assert any("invalid" in o for o in result["overrides"])
    json.dumps(result, allow_nan=False)


def test_missing_information_lists_missing_fields_and_not_given_reasons():
    features = {**GOOD_FEATURES, "annual_inc": float("nan"), "fico_score": 200}
    not_given = {"feature": "emp_length", "label": "Length of employment",
                 "display_value": "not given"}  # fmt: skip
    given = {
        "feature": "dti",
        "label": "Debt-to-income ratio",
        "display_value": "15.0%",
    }
    items = missing_information(features, [not_given, given])
    assert items == [
        "your annual income",
        "your permission to check your credit report, so we can confirm your credit score",
        "your length of employment",
    ]
    assert missing_information(GOOD_FEATURES, [given]) == []


@pytest.mark.usefixtures("mocked_llm", "fake_scores")
def test_blank_income_is_a_review_with_missing_info():
    result = pipeline.score_applicant({**REVIEW_LIKE, "annual_inc": None})
    assert result["band"] == "Review"
    assert "Annual income is missing or zero" in result["rule_fired"]
    assert result["missing_info"][0] == "your annual income"
