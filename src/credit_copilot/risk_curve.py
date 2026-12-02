"""Risk appetite table for the manager panel, built from the validation split only.

For every saved model this writes models/<model_id>/risk_curve.json with:
- approve_rows: for each target maximum default rate among approved loans (4% to 12%), the approve
  cut that train.choose_thresholds would pick, and the validation approval share and approved default
  rate at that cut. The 8% row is the model's saved approve cut.
- decline_rows: for each decline cut (0.30 to 0.60), the validation share declined and the default
  rate among declined loans.

The app reads only these json files, so it never touches data at runtime. The test split is never
read here (load_train_and_valid reads only train and validation).

Run on the PC, with data/processed/ copied from Drive (see train.data_file and candidates_folder):
    uv run python -m credit_copilot.risk_curve --base .
"""

import argparse
import json
from datetime import UTC, datetime

import joblib
import numpy as np

# credit_copilot.train is imported inside the functions that build the curves, so the app can use
# cut_for_target without loading the training libraries.

# 0.040, 0.045, ..., 0.120 and 0.30, 0.31, ..., 0.60
TARGETS = [round(0.04 + step * 0.005, 3) for step in range(17)]
DECLINE_CUTS = [round(0.30 + step * 0.01, 2) for step in range(31)]


def approve_rows(probability, y):
    """One row per target: the approve cut by the train.py rule and what it does on validation."""
    from credit_copilot.train import choose_thresholds

    rows = []
    for target in TARGETS:
        cut = choose_thresholds(probability, y, max_default_rate=target)[
            "approve_below"
        ]
        approved = probability < cut
        approved_default_rate = float(y[approved].mean()) if approved.any() else 0.0
        assert approved_default_rate <= target
        rows.append(
            {
                "target_max_default_rate": target,
                "approve_below": cut,
                "approved_count": int(approved.sum()),
                "approval_share": round(float(approved.mean()), 6),
                "approved_default_rate": round(approved_default_rate, 6),
            }
        )
    return rows


def decline_rows(probability, y):
    """One row per decline cut: share declined (probability above the cut) and their default rate."""
    rows = []
    for cut in DECLINE_CUTS:
        declined = probability > cut
        declined_default_rate = float(y[declined].mean()) if declined.any() else 0.0
        rows.append(
            {
                "decline_above": cut,
                "declined_count": int(declined.sum()),
                "decline_share": round(float(declined.mean()), 6),
                "declined_default_rate": round(declined_default_rate, 6),
            }
        )
    return rows


def build_curve(base, model_id, valid):
    """The risk curve of one saved model, from its saved validation scores and calibrator."""
    from credit_copilot.train import APPROVE_MAX_DEFAULT_RATE, candidates_folder

    folder = f"{base}/models/{model_id}"
    with open(f"{folder}/metadata.json") as f:
        metadata = json.load(f)
    raw = np.load(f"{candidates_folder(base)}/{model_id}_valid.npy")
    assert len(raw) == len(valid) == metadata["validation_rows"]
    calibrator = joblib.load(f"{folder}/calibrator.joblib")
    probability = calibrator.predict(raw)
    y = valid["default"].to_numpy()

    curve = {
        "model_id": model_id,
        "display_name": metadata["display_name"],
        "source": "validation only",
        "validation_rows": len(valid),
        "validation_default_rate": round(float(y.mean()), 6),
        "default_thresholds": metadata["thresholds"],
        "approve_rule": (
            "Approve below the highest cut, rounded down to 4 decimals, where the validation "
            "default rate among approved loans is at most the target (train.choose_thresholds)."
        ),
        "decline_rule": "Decline when the calibrated probability is above the decline cut.",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "approve_rows": approve_rows(probability, y),
        "decline_rows": decline_rows(probability, y),
    }

    # The 8% row must be exactly the model's saved approve cut.
    saved_row = cut_for_target(curve, APPROVE_MAX_DEFAULT_RATE)
    assert saved_row["approve_below"] == metadata["thresholds"]["approve_below"]
    return curve


def cut_for_target(curve, target):
    """The approve row for the nearest target at or below the given one. A target below the
    smallest step gets the smallest (strictest) row; above the largest step, the largest row."""
    rows = curve["approve_rows"]
    chosen = rows[0]
    for row in rows:
        if row["target_max_default_rate"] <= target + 1e-9:
            chosen = row
    return chosen


def build_all(base):
    from credit_copilot.train import load_train_and_valid

    train, valid, _ = load_train_and_valid(base)
    # Only train and validation rows were read, never test.
    assert set(train["split"]) | set(valid["split"]) == {"train", "valid"}
    del train
    with open(f"{base}/models/index.json") as f:
        index = json.load(f)
    print(f"validation rows: {len(valid)} (source: validation only, test not read)")
    for entry in index["models"]:
        model_id = entry["model_id"]
        curve = build_curve(base, model_id, valid)
        with open(f"{base}/models/{model_id}/risk_curve.json", "w") as f:
            json.dump(curve, f, indent=2)
        print(f"\n{model_id}: saved cuts {curve['default_thresholds']}")
        print("  target  approve_below  approval_share  approved_default_rate")
        for row in curve["approve_rows"]:
            print(
                f"  {row['target_max_default_rate']:.3f}  {row['approve_below']:.4f}"
                f"         {row['approval_share']:.4f}          {row['approved_default_rate']:.4f}"
            )
        print("  decline_above  decline_share  declined_default_rate")
        for row in curve["decline_rows"]:
            print(
                f"  {row['decline_above']:.2f}           {row['decline_share']:.4f}"
                f"         {row['declined_default_rate']:.4f}"
            )
        print(f"  wrote models/{model_id}/risk_curve.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="folder with data/processed/ and models/"
    )
    args = parser.parse_args()
    build_all(args.base)


if __name__ == "__main__":
    main()
