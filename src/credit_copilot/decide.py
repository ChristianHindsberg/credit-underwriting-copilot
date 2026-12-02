"""Turn a calibrated default probability into a band: Approve, Review or Decline.

The cuts and override limits come from the manager settings (settings.py). Overrides always send
the file to a human.
"""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def bad_required_fields(features):
    """Each required field that is missing or impossible, mapped to a short problem text."""
    problems = {}
    income = features.get("annual_inc")
    if pd.isna(income) or income <= 0:
        problems["annual_inc"] = "Annual income is missing or zero"
    loan_amount = features.get("loan_amnt")
    if pd.isna(loan_amount) or loan_amount <= 0:
        problems["loan_amnt"] = "loan amount is missing"
    if pd.isna(features.get("term")):
        problems["term"] = "term is missing"
    dti = features.get("dti")
    if pd.isna(dti):
        problems["dti"] = "DTI is missing"
    elif dti < 0:
        problems["dti"] = "DTI is negative"
    fico = features.get("fico_score")
    if pd.isna(fico) or not 300 <= fico <= 850:
        problems["fico_score"] = "FICO score is missing or outside 300 to 850"
    return problems


def find_overrides(features, limits):
    """Return plain sentences for every rule that forces a manual review."""
    overrides = []
    problems = bad_required_fields(features)
    if "annual_inc" in problems:
        overrides.append(problems.pop("annual_inc"))
    dti = features.get("dti")
    if not pd.isna(dti) and dti > limits["max_dti"]:
        overrides.append(f"DTI {dti:.1f} is above the limit of {limits['max_dti']}")
    loan_to_income = features.get("loan_to_income")
    if not pd.isna(loan_to_income) and loan_to_income > limits["max_loan_to_income"]:
        overrides.append(
            f"Loan-to-income {loan_to_income:.2f} is above the limit of "
            f"{limits['max_loan_to_income']}"
        )
    if problems:
        overrides.append("The record is invalid: " + ", ".join(problems.values()))
    return overrides


# How each missing or impossible field is asked for in the information request email.
MISSING_ITEMS = {
    "annual_inc": "your annual income",
    "loan_amnt": "the loan amount you would like to borrow",
    "term": "the loan term you would like (36 or 60 months)",
    "dti": "your monthly debt payments, so we can work out your debt-to-income ratio",
    "fico_score": "your permission to check your credit report, so we can confirm your credit score",
}


def missing_information(features, reasons):
    """What to ask the applicant for, in plain words.

    The required fields that are missing or impossible (the same checks as the override rules),
    then any top reason whose value is "not given".
    """
    missing = list(bad_required_fields(features))
    items = [MISSING_ITEMS[feature] for feature in missing]
    for r in reasons:
        if r["display_value"] == "not given" and r["feature"] not in missing:
            missing.append(r["feature"])
            items.append(MISSING_ITEMS.get(r["feature"], "your " + r["label"].lower()))
    return items


def probability_text(probability, cuts):
    """Show the probability with 4 decimals, or more if it would look equal to one of the cuts.

    For example 0.12676 next to an approve cut of 0.1268 is shown as 0.12676, not 0.1268.
    """
    if probability in cuts:
        return f"{probability:.4f}"
    for decimals in range(4, 10):
        text = f"{probability:.{decimals}f}"
        if all(float(text) != cut for cut in cuts):
            return text
    return text


def choose_band(probability, applicant_features, thresholds, limits):
    """Return (band, rule_fired, overrides).

    Approve below `approve_below`, Decline above `decline_above`, Review in between.
    Any override (limits: max_dti and max_loan_to_income) forces Review whatever the probability.
    """
    approve_below = thresholds["approve_below"]
    decline_above = thresholds["decline_above"]

    overrides = find_overrides(applicant_features, limits)
    if overrides:
        return (
            "Review",
            "Sent to Review by override: " + "; ".join(overrides),
            overrides,
        )

    shown = probability_text(probability, [approve_below, decline_above])
    if probability < approve_below:
        rule = f"Probability {shown} is below the approve cut {approve_below:.4f}"
        return "Approve", rule, []
    if probability > decline_above:
        rule = f"Probability {shown} is above the decline cut {decline_above:.4f}"
        return "Decline", rule, []
    rule = (
        f"Probability {shown} is between the approve cut {approve_below:.4f} "
        f"and the decline cut {decline_above:.4f}"
    )
    return "Review", rule, []
