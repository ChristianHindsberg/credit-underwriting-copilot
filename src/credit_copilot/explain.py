"""Reason codes: the features that push one applicant's score towards default, from SHAP.

Decline reasons always come from here (the model), never from the LLM.
"""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

# One entry per model feature. The sentences are direction-neutral: SHAP can push a score towards
# default from either side of a feature (a very long credit history, for example), so each sentence
# says only that the feature raised the risk. The applicant's value is shown next to it.
REASON_CODES = {
    "loan_amnt": {
        "code": "R01",
        "label": "Loan amount",
        "sentence": "The requested loan amount raised the estimated risk.",
    },
    "term": {
        "code": "R02",
        "label": "Loan term",
        "sentence": "The repayment term raised the estimated risk.",
    },
    "emp_length": {
        "code": "R03",
        "label": "Length of employment",
        "sentence": "The length of employment (or its absence) raised the estimated risk.",
    },
    "annual_inc": {
        "code": "R04",
        "label": "Annual income",
        "sentence": "The annual income raised the estimated risk.",
    },
    "dti": {
        "code": "R05",
        "label": "Debt-to-income ratio",
        "sentence": "The debt-to-income ratio raised the estimated risk.",
    },
    "delinq_2yrs": {
        "code": "R06",
        "label": "Recent delinquencies",
        "sentence": "The number of delinquencies in the past two years raised the estimated risk.",
    },
    "fico_score": {
        "code": "R07",
        "label": "Credit score",
        "sentence": "The credit score raised the estimated risk.",
    },
    "credit_history_years": {
        "code": "R08",
        "label": "Length of credit history",
        "sentence": "The length of credit history raised the estimated risk.",
    },
    "inq_last_6mths": {
        "code": "R09",
        "label": "Recent credit inquiries",
        "sentence": "The number of credit inquiries in the past six months raised the estimated risk.",
    },
    "open_acc": {
        "code": "R10",
        "label": "Open credit accounts",
        "sentence": "The number of open credit accounts raised the estimated risk.",
    },
    "pub_rec": {
        "code": "R11",
        "label": "Public records",
        "sentence": "The number of derogatory public records raised the estimated risk.",
    },
    "revol_bal": {
        "code": "R12",
        "label": "Revolving balance",
        "sentence": "The revolving credit balance raised the estimated risk.",
    },
    "revol_util": {
        "code": "R13",
        "label": "Revolving credit utilisation",
        "sentence": "The share of revolving credit in use raised the estimated risk.",
    },
    "total_acc": {
        "code": "R14",
        "label": "Total credit accounts",
        "sentence": "The total number of credit accounts raised the estimated risk.",
    },
    "mort_acc": {
        "code": "R15",
        "label": "Mortgage accounts",
        "sentence": "The number of mortgage accounts raised the estimated risk.",
    },
    "pub_rec_bankruptcies": {
        "code": "R16",
        "label": "Bankruptcies",
        "sentence": "The number of bankruptcies on file raised the estimated risk.",
    },
    "loan_to_income": {
        "code": "R17",
        "label": "Loan amount relative to income",
        "sentence": "The loan amount relative to income raised the estimated risk.",
    },
    "home_ownership": {
        "code": "R18",
        "label": "Housing status",
        "sentence": "Housing status (rent, own or mortgage) raised the estimated risk.",
    },
    "verification_status": {
        "code": "R19",
        "label": "Income verification",
        "sentence": "The income verification status raised the estimated risk.",
    },
    "purpose": {
        "code": "R20",
        "label": "Loan purpose",
        "sentence": "The stated purpose of the loan raised the estimated risk.",
    },
    "application_type": {
        "code": "R21",
        "label": "Application type",
        "sentence": "The application type raised the estimated risk.",
    },
}

HOUSING_WORDS = {
    "RENT": "renting",
    "OWN": "owns the home",
    "MORTGAGE": "paying a mortgage",
}


def money_text(value):
    sign = "-" if round(value) < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def percent_text(value):
    """Lending Club already gives dti and revol_util as percents."""
    return f"{value:.1f}%"


def count_text(value):
    return f"{value:.0f}"


def months_text(value):
    return f"{value:.0f} months"


def years_text(value):
    return f"{value:.1f} years"


def employment_text(value):
    """prepare_data turns "< 1 year" into 0 and "10+ years" into 10."""
    years = round(value)
    if years < 1:
        return "less than 1 year"
    if years >= 10:
        return "10+ years"
    return "1 year" if years == 1 else f"{years} years"


def loan_to_income_text(value):
    return f"{value:.2f} ({value:.0%} of annual income)"


# How each number feature's value is shown to people and to the LLM (see display_value).
NUMBER_FORMATS = {
    "loan_amnt": money_text,
    "annual_inc": money_text,
    "revol_bal": money_text,
    "dti": percent_text,
    "revol_util": percent_text,
    "fico_score": count_text,
    "delinq_2yrs": count_text,
    "inq_last_6mths": count_text,
    "open_acc": count_text,
    "pub_rec": count_text,
    "total_acc": count_text,
    "mort_acc": count_text,
    "pub_rec_bankruptcies": count_text,
    "term": months_text,
    "credit_history_years": years_text,
    "emp_length": employment_text,
    "loan_to_income": loan_to_income_text,
}


def display_value(feature, value):
    """The applicant's value in plain words with its unit, for example "$42,000" or
    "48.8 years". The raw number stays in the reason's "value" field.

    A missing, infinite or non-numeric value of a number feature is shown as "not given".
    """
    if value is None or pd.isna(value):
        return "not given"
    if feature == "home_ownership":
        return HOUSING_WORDS.get(str(value).upper(), "other housing")
    if feature not in NUMBER_FORMATS:
        # Other categories, for example "DEBT_CONSOLIDATION" -> "debt consolidation".
        return str(value).replace("_", " ").lower()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "not given"
    if not np.isfinite(value):
        return "not given"
    return NUMBER_FORMATS[feature](value)


_explainers = {}


def _tree_impacts(model, features):
    """SHAP TreeExplainer values. CatBoost sits behind a step that turns categories into text."""
    if isinstance(model, Pipeline):
        model, features = model[-1], model[:-1].transform(features)
    if id(model) not in _explainers:
        _explainers[id(model)] = shap.TreeExplainer(model)
    return np.asarray(_explainers[id(model)].shap_values(features))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _replacement_impacts(model, features_row):
    """For logistic regression and the MLP: how much the log-odds of default drop when one feature
    at a time is set back to the typical train applicant (model.reference_values_). For logistic
    regression this is exactly coefficient x (value - reference) in the model's own scale."""
    variants = pd.concat([features_row] * features_row.shape[1], ignore_index=True)
    for i, col in enumerate(features_row.columns):
        variants.loc[i, col] = model.reference_values_[col]
    applicant = _logit(model.predict_proba(features_row)[:, 1])
    return (applicant - _logit(model.predict_proba(variants)[:, 1]))[np.newaxis, :]


def feature_impacts(model, features):
    """One impact per feature (log-odds scale, positive = towards default) for each row.
    The replacement method handles one applicant at a time."""
    if hasattr(model, "reference_values_"):
        return _replacement_impacts(model, features)
    return _tree_impacts(model, features)


def top_reasons(model, features_row, n=3):
    """The n features pushing this applicant's score most towards default (largest positive impact).

    features_row is a one-row DataFrame from build_features + set_categories. Tree models use
    SHAP values; logistic regression and the MLP use the replacement method above. Features
    that lower the risk are never returned, so there can be fewer than n reasons. Each "value"
    is the raw feature value; pipeline.plain_value turns it into a JSON-friendly number.
    """
    impacts = feature_impacts(model, features_row)[0]
    reasons = []
    for i in np.argsort(impacts)[::-1][:n]:
        if impacts[i] <= 0:
            break
        feature = features_row.columns[i]
        reasons.append(
            {
                "code": REASON_CODES[feature]["code"],
                "feature": feature,
                "label": REASON_CODES[feature]["label"],
                "value": features_row.iloc[0][feature],
                "sentence": REASON_CODES[feature]["sentence"],
                "impact": round(float(impacts[i]), 4),
            }
        )
    return reasons
