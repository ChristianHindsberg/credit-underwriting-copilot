"""Load the Lending Club file, keep 2012-2015 loans with a known outcome, build features, split by time.

The same functions clean one applicant typed into the app, so training and scoring always match.

Build the prepared table from the raw Lending Club file:
    uv run python -m credit_copilot.prepare_data data/raw/accepted_2007_to_2018Q4.csv.gz data/processed/loans.parquet
"""

import argparse
import os

import numpy as np
import pandas as pd

# Information known when the application arrives. Only these raw columns feed the model.
ALLOWED_COLUMNS = [
    "loan_amnt",
    "term",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "earliest_cr_line",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "application_type",
]

# Known only after the loan was made (leakage). The model must never see these.
BANNED_COLUMNS = [
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "last_fico_range_high",
    "last_fico_range_low",
    "last_credit_pull_d",
    "funded_amnt_inv",
    "pymnt_plan",
]
BANNED_PREFIXES = ["hardship_", "settlement_", "debt_settlement_"]

# Left out on purpose: Lending Club's own pricing, geography, free text.
EXCLUDED_COLUMNS = [
    "grade",
    "sub_grade",
    "int_rate",
    "installment",
    "zip_code",
    "addr_state",
    "emp_title",
    "desc",
    "title",
]

CATEGORICAL_FEATURES = [
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type",
]
NUMERIC_FEATURES = [
    "loan_amnt",
    "term",
    "emp_length",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_score",
    "credit_history_years",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "loan_to_income",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BAD_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
]
GOOD_STATUSES = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]

# Columns read from the raw file: features, label, dates, and addr_state only for the fairness check.
READ_COLUMNS = ["id"] + ALLOWED_COLUMNS + ["issue_d", "loan_status", "addr_state"]


def is_banned(column):
    return column in BANNED_COLUMNS or any(
        column.startswith(p) for p in BANNED_PREFIXES
    )


def check_no_banned_columns(columns):
    """Stop if any leakage or excluded column reaches the model."""
    bad = [c for c in columns if is_banned(c) or c in EXCLUDED_COLUMNS]
    assert not bad, f"Banned or excluded columns in the feature list: {bad}"


def load_raw(path):
    raw = pd.read_csv(path, usecols=READ_COLUMNS, low_memory=False)
    raw["issue_d"] = pd.to_datetime(raw["issue_d"], format="%b-%Y", errors="coerce")
    return raw


def add_label_and_window(raw):
    """Keep loans issued 2012-2015 with a resolved outcome. default = 1 for charged off / default."""
    loans = raw[raw["issue_d"].dt.year.between(2012, 2015)].copy()
    loans = loans[loans["loan_status"].isin(BAD_STATUSES + GOOD_STATUSES)]
    loans["default"] = loans["loan_status"].isin(BAD_STATUSES).astype(int)
    return loans


def _to_number(series):
    """Turn values like ' 36 months' or '45.2%' into numbers."""
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.extract(r"(-?\d+\.?\d*)")[0]
    return pd.to_numeric(series, errors="coerce")


def _emp_length_years(series):
    text = series.astype(str)
    years = text.str.extract(r"(\d+)")[0].astype(float)
    years[text.str.contains("<", regex=False)] = 0.0
    years[series.isna()] = np.nan
    return years


def _to_date(series):
    """Parse dates like 'Aug-2003' (Lending Club) or '2003-08-01' (the app)."""
    dates = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    others = series[dates.isna() & series.notna()]
    dates[others.index] = pd.to_datetime(others, format="mixed", errors="coerce")
    return dates


def build_features(df):
    """Clean raw application columns into model features. Works for the full file or one applicant."""
    out = pd.DataFrame(index=df.index)
    out["loan_amnt"] = _to_number(df["loan_amnt"])
    out["term"] = _to_number(df["term"])
    out["emp_length"] = _emp_length_years(df["emp_length"])
    out["annual_inc"] = _to_number(df["annual_inc"])
    for col in [
        "dti",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "mort_acc",
        "pub_rec_bankruptcies",
    ]:
        out[col] = _to_number(df[col])
    out["fico_score"] = (
        _to_number(df["fico_range_low"]) + _to_number(df["fico_range_high"])
    ) / 2

    issue = _to_date(df["issue_d"])
    earliest = _to_date(df["earliest_cr_line"])
    out["credit_history_years"] = (issue - earliest).dt.days / 365.25

    income = out["annual_inc"].where(out["annual_inc"] > 0)
    out["loan_to_income"] = out["loan_amnt"] / income
    # float64 guard: the models were trained and checked on float64 numbers. A whole-number
    # column (int64) or a float32 copy can shift edge values in the MLP's QuantileTransformer.
    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].astype("float64")

    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].astype("string").str.strip().str.upper()
    check_no_banned_columns(out.columns)
    return out[FEATURES]


def set_categories(features, categories):
    """Give categorical columns the fixed category list from training (unknown values become missing)."""
    features = features.copy()
    for col in CATEGORICAL_FEATURES:
        known = features[col].where(features[col].isin(categories[col]))
        features[col] = pd.Categorical(known, categories=categories[col])
    return features


def categories_as_text(features):
    """CatBoost needs text categories without missing values. It lives here, not in train.py,
    so the saved CatBoost pipeline can be loaded wherever this module is importable."""
    features = features.copy()
    for col in CATEGORICAL_FEATURES:
        features[col] = features[col].astype("string").fillna("MISSING").astype(str)
    return features


def split_by_time(loans):
    """Out-of-time split: train 2012-2014, validation 2015 H1, test 2015 H2."""
    year, month = loans["issue_d"].dt.year, loans["issue_d"].dt.month
    split = pd.Series("train", index=loans.index)
    split[(year == 2015) & (month <= 6)] = "valid"
    split[(year == 2015) & (month >= 7)] = "test"
    return split


def prepare(raw_path):
    """Full pipeline: returns one table with features, label, split and context columns."""
    loans = add_label_and_window(load_raw(raw_path))
    table = build_features(loans)
    table["default"] = loans["default"]
    table["split"] = split_by_time(loans)
    # Context columns kept for reports and sample applicants, never used as features.
    for col in [
        "id",
        "issue_d",
        "addr_state",
        "loan_status",
        "earliest_cr_line",
        "fico_range_low",
        "fico_range_high",
    ]:
        table["ctx_" + col] = loans[col]
    # Raw values, so sample applicants can be typed back into the app.
    for col in ALLOWED_COLUMNS:
        table["raw_" + col] = loans[col]
    return table.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_file", help="the raw Lending Club CSV (can be .csv.gz)")
    parser.add_argument("out_file", help="where to write the prepared table (.parquet)")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    table = prepare(args.raw_file)
    table.to_parquet(args.out_file)
    print(f"wrote {len(table)} rows to {args.out_file}")


if __name__ == "__main__":
    main()
