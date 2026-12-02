"""Final evaluation: score the test split with every saved model and its thresholds already
fixed on validation. Test metrics are reported, never used to choose anything.

Runs in Colab after `train.py finish`, or on the PC from the repo (data in data/processed/):
    python -m credit_copilot.evaluate --base /content/drive/MyDrive/credit-copilot
    uv run python -m credit_copilot.evaluate --base .
"""

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import wandb
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from credit_copilot.explain import feature_impacts
from credit_copilot.prepare_data import (
    ALLOWED_COLUMNS,
    FEATURES,
    check_no_banned_columns,
    set_categories,
)
from credit_copilot.train import (
    WANDB_PROJECT,
    bootstrap_ci,
    data_file,
    score_metrics,
)

BANDS = ["Approve", "Review", "Decline"]
SHAP_ROWS = 2000
DECLINE_EXAMPLE_MARGIN = 0.15
# Kept in every model's test_metrics. Update it if test is ever scored again.
TEST_SCORING_NOTE = (
    "Test was scored four times: three Colab runs on 28 Nov 2026 and one PC run on 29 Nov 2026. "
    "No choice was made from test in any run. Run 1 had a float32 bug in the MLP and logistic "
    "regression, run 2 followed their float64 refit, run 3 followed a second refit of the "
    "baselines and CatBoost's approve cut rounded down from 0.1267 to 0.1266, and run 4 followed "
    "the XGBoost rebuild on Windows. Runs 3 and 4 give identical test metrics for all four models."
)


def load_split(base, split, categories):
    """One split: the full table (with raw columns for sample applicants) and model-ready features."""
    table = pd.read_parquet(data_file(base), filters=[("split", "==", split)])
    features = set_categories(table[FEATURES], categories)
    check_no_banned_columns(features.columns)
    return table, features


def load_model_folder(base, model_id):
    folder = f"{base}/models/{model_id}"
    with open(f"{folder}/metadata.json") as f:
        metadata = json.load(f)
    model = joblib.load(f"{folder}/model.joblib")
    calibrator = joblib.load(f"{folder}/calibrator.joblib")
    return model, calibrator, metadata


def assign_bands(probability, thresholds):
    return np.where(
        probability < thresholds["approve_below"],
        "Approve",
        np.where(probability > thresholds["decline_above"], "Decline", "Review"),
    )


def band_summary(probability, y, thresholds):
    """Share of applicants and default rate in each band."""
    bands = pd.Series(assign_bands(probability, thresholds), name="band")
    summary = pd.DataFrame({"band": bands, "default": np.asarray(y)}).groupby("band")
    table = summary["default"].agg(applicants="size", default_rate="mean")
    table["share"] = table["applicants"] / len(bands)
    return table.reindex(BANDS).fillna(0)


def approval_curve(probability, y):
    """Approve the safest x% of applicants: default rate among the approved, for every x."""
    order = np.argsort(probability, kind="stable")
    defaults = np.asarray(y)[order]
    approved = np.arange(1, len(defaults) + 1)
    return approved / len(defaults), np.cumsum(defaults) / approved


def plot_roc(y, scores, path):
    """scores: {display name: raw scores}."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, raw in scores.items():
        fpr, tpr, _ = roc_curve(y, raw)
        ax.plot(
            fpr, tpr, label=f"{name} (ROC AUC {score_metrics(y, raw)['roc_auc']:.3f})"
        )
    ax.plot([0, 1], [0, 1], "--", color="grey", label="random")
    ax.set(
        xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set"
    )
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr(y, scores, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, raw in scores.items():
        precision, recall, _ = precision_recall_curve(y, raw)
        pr_auc = score_metrics(y, raw)["pr_auc"]
        ax.plot(recall, precision, label=f"{name} (PR AUC {pr_auc:.3f})")
    ax.axhline(np.mean(y), ls="--", color="grey", label=f"base rate {np.mean(y):.3f}")
    ax.set(
        xlabel="Recall (defaults caught)",
        ylabel="Precision",
        title="Precision-recall, test set",
    )
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(y, raw, probability, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for scores, label in [
        (raw, "raw model score"),
        (probability, "calibrated (isotonic)"),
    ]:
        observed, predicted = calibration_curve(
            y, scores, n_bins=15, strategy="quantile"
        )
        brier = score_metrics(y, scores)["brier"]
        ax.plot(predicted, observed, "o-", label=f"{label}, Brier {brier:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.set(
        xlabel="Predicted default probability",
        ylabel="Observed default rate",
        title=title,
    )
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_approval_curve(curves, thresholds, path):
    """curves: {label: (calibrated probability, outcomes)}; the dot marks the approve cut."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, (probability, y) in curves.items():
        approval_rate, bad_rate = approval_curve(probability, y)
        ax.plot(approval_rate, bad_rate, label=label)
        approved = int(np.sum(probability < thresholds["approve_below"]))
        ax.plot(approval_rate[approved - 1], bad_rate[approved - 1], "o", color="black")
    ax.axhline(0.08, ls="--", color="grey", label="8% limit for approved loans")
    ax.set(
        xlabel="Approval rate (safest applicants first)",
        ylabel="Default rate among approved",
        title="Approval rate vs default rate (dot = approve cut)",
    )
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(model, features, path):
    impacts = feature_impacts(model, features)
    shap.summary_plot(impacts, features, show=False, max_display=15)
    plt.title("SHAP values (log-odds of default), test sample")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def pick_sample_applicants(table, probability, y, thresholds):
    """Three real test rows for the app's "Load example" buttons, one per band.

    Only rows that no override rule would send to Review (income > 0, dti <= 45,
    loan-to-income <= 0.5), so each example lands in its own band in the app.
    Each example shows the typical outcome of its band (repaid for Approve,
    defaulted for Decline, either for Review). The Decline example sits well above
    the decline cut, so the other models decline it too.
    """
    bands = assign_bands(probability, thresholds)
    clean = (
        (table["annual_inc"] > 0)
        & (table["dti"] <= 45)
        & (table["loan_to_income"] <= 0.5)
    ).to_numpy()
    clear_decline = probability >= thresholds["decline_above"] + DECLINE_EXAMPLE_MARGIN
    wanted_outcome = {"Approve": y == 0, "Review": True, "Decline": (y == 1) & clear_decline}
    rng = np.random.default_rng(42)
    rows = [
        rng.choice(np.flatnonzero((bands == band) & clean & wanted_outcome[band]))
        for band in BANDS
    ]
    picked = table.iloc[rows]
    samples = pd.DataFrame(
        {
            "id": picked["ctx_id"].astype(str).to_numpy(),
            "issue_d": picked["ctx_issue_d"].dt.strftime("%Y-%m-%d").to_numpy(),
        }
    )
    for col in ALLOWED_COLUMNS:
        samples[col] = picked["raw_" + col].to_numpy()
    samples["default"] = y[rows]
    samples["example_band"] = BANDS
    samples["is_example"] = 1
    samples["model_probability"] = np.round(probability[rows], 4)
    return samples


def evaluate(base):
    """The only place the test split is scored, once per saved model."""
    with open(f"{base}/models/index.json") as f:
        index = json.load(f)
    figures = f"{base}/reports/figures"
    default_id = index["default"]
    run = wandb.init(project=WANDB_PROJECT, name="test-evaluation", group="final")

    # All models share the category lists from train, so the test split is read once.
    categories = load_model_folder(base, default_id)[2]["categories"]
    test, test_features = load_split(base, "test", categories)
    y = test["default"].to_numpy()
    # Validation is scored again only to report each model's bands at its fixed thresholds.
    valid, valid_features = load_split(base, "valid", categories)
    valid_y = valid["default"].to_numpy()
    raw_scores = {}
    for entry in index["models"]:
        model, calibrator, metadata = load_model_folder(base, entry["model_id"])
        valid_probability = calibrator.predict(
            model.predict_proba(valid_features)[:, 1]
        )
        valid_bands = band_summary(valid_probability, valid_y, metadata["thresholds"])
        metadata["validation_metrics"]["bands"] = valid_bands.round(4).to_dict(
            orient="index"
        )
        raw = model.predict_proba(test_features)[:, 1]
        probability = calibrator.predict(raw)
        bands = band_summary(probability, y, metadata["thresholds"])
        test_metrics = score_metrics(y, raw)
        test_metrics.update(bootstrap_ci(y, raw))
        test_metrics["brier_calibrated"] = score_metrics(y, probability)["brier"]
        test_metrics["rows"] = len(y)
        test_metrics["default_rate"] = float(y.mean())
        test_metrics["bands"] = bands.round(4).to_dict(orient="index")
        test_metrics["note"] = TEST_SCORING_NOTE
        metadata["test_metrics"] = test_metrics
        with open(f"{base}/models/{entry['model_id']}/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        entry["test_pr_auc"] = test_metrics["pr_auc"]
        entry["test_roc_auc"] = test_metrics["roc_auc"]
        raw_scores[metadata["display_name"]] = raw
        run.log(
            {
                f"test/{entry['model_id']}/{k}": v
                for k, v in entry.items()
                if "test" in k
            }
        )
        print(entry["model_id"], json.dumps(test_metrics, indent=2), flush=True)
        if entry["model_id"] == default_id:
            default = (model, metadata, raw, probability, valid_probability)

    with open(f"{base}/models/index.json", "w") as f:
        json.dump(index, f, indent=2)
    plot_roc(y, raw_scores, f"{figures}/roc.png")
    plot_pr(y, raw_scores, f"{figures}/pr.png")

    model, metadata, raw, probability, valid_probability = default
    name = metadata["display_name"]
    plot_calibration(
        y,
        raw,
        probability,
        f"Calibration, test set ({name})",
        f"{figures}/calibration.png",
    )
    curves = {
        "validation (2015 H1)": (valid_probability, valid_y),
        "test (2015 H2)": (probability, y),
    }
    plot_approval_curve(
        curves, metadata["thresholds"], f"{figures}/approval_vs_bad_rate.png"
    )
    sample = test_features.sample(n=SHAP_ROWS, random_state=42)
    plot_shap_summary(model, sample, f"{figures}/shap_summary.png")

    samples = pick_sample_applicants(test, probability, y, metadata["thresholds"])
    samples.to_csv(f"{base}/sample_applicants.csv", index=False)
    run.summary.update({"default_model": default_id})
    run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="folder with data/, models/, reports/"
    )
    evaluate(parser.parse_args().base)


if __name__ == "__main__":
    main()
