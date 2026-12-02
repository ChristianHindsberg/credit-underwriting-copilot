"""Fairness and stability checks for the default model.

Reports only: nothing here is tuned or chosen. The model and its approve cut were fixed on
validation; the test split (2015 H2) is read here only to describe how the model behaves.

1. By group on test (top 10 states, income quintile, home ownership): approval rate, default rate
   among approved, overall default rate and mean predicted PD (calibration within the group).
   `ctx_addr_state` is used only here and is never a model feature.
2. ROC AUC and PR AUC by issue quarter (train quarters are in-sample, 2015 Q1-Q4 are not).

The business curve (approval rate vs default rate among approved) is already drawn by
evaluate.py as reports/figures/approval_vs_bad_rate.png, so it is not repeated here.

Run on the PC from the repo root (models from models/, data from data/processed/loans.parquet,
found by train.data_file):
    uv run python -m credit_copilot.fairness
or point --data-base at the Drive folder that holds data/loans.parquet:
    uv run python -m credit_copilot.fairness --data-base "path/to/My Drive/credit-copilot"
"""

import argparse
import json

import matplotlib.pyplot as plt
import pandas as pd

from credit_copilot.evaluate import assign_bands, load_model_folder, load_split
from credit_copilot.train import score_metrics

TOP_STATES = 10
# Smaller groups (home ownership "ANY" has 2 test loans) are too noisy to report.
MIN_GROUP_SIZE = 100
APPROVED_DEFAULT_TARGET = 0.08  # config.yaml bands.approve_max_default_rate
SAMPLE_NAMES = {
    "train": "train (in-sample)",
    "valid": "validation",
    "test": "test",
}


def score_split(base, split, model, calibrator, metadata):
    """The split's table with the raw model score, the calibrated default probability (`pd`)
    and the band added."""
    table, features = load_split(base, split, metadata["categories"])
    table["raw_score"] = model.predict_proba(features)[:, 1]
    table["pd"] = calibrator.predict(table["raw_score"])
    table["band"] = assign_bands(table["pd"].to_numpy(), metadata["thresholds"])
    return table


def add_groups(test):
    """The three grouping columns used in the fairness table."""
    top_states = test["ctx_addr_state"].value_counts().index[:TOP_STATES]
    test["state"] = test["ctx_addr_state"].where(
        test["ctx_addr_state"].isin(top_states)
    )
    quintile, edges = pd.qcut(test["annual_inc"], 5, labels=False, retbins=True)
    # Bins are right-closed: Q2 is "above 42k, up to 57k". Incomes in thousands of dollars;
    # no "$" sign because matplotlib reads it as maths.
    k = [f"{edge / 1000:.0f}k" for edge in edges]
    labels = [f"Q1 (up to {k[1]})"]
    labels += [f"Q{q + 1} (over {k[q]}, up to {k[q + 1]})" for q in range(1, 4)]
    labels += [f"Q5 (over {k[4]})"]
    test["income_quintile"] = quintile.map(dict(enumerate(labels)))
    test["home_ownership"] = test["home_ownership"].astype(str)
    return test


def group_table(test, group_type):
    """One row per group: volume, approval, default rates and calibration gap."""
    rows = []
    for group, part in test.groupby(group_type):
        if len(part) < MIN_GROUP_SIZE:
            continue
        approved = part[part["band"] == "Approve"]
        rows.append(
            {
                "group_type": group_type,
                "group": group,
                "applicants": len(part),
                "share": len(part) / len(test),
                "approved": len(approved),
                "approval_rate": len(approved) / len(part),
                "default_rate_approved": approved["default"].mean(),
                "default_rate": part["default"].mean(),
                "mean_pd": part["pd"].mean(),
                "calibration_gap": part["pd"].mean() - part["default"].mean(),
            }
        )
    table = pd.DataFrame(rows)
    if group_type == "state":
        table = table.sort_values("applicants", ascending=False)
    return table


def fairness_groups(test):
    test = add_groups(test)
    tables = [
        group_table(test, g) for g in ["state", "income_quintile", "home_ownership"]
    ]
    return pd.concat(tables, ignore_index=True)


def metrics_by_quarter(scored):
    """scored: {split: scored table}. ROC AUC and PR AUC for each issue quarter, on the raw
    score as in evaluate.py (isotonic calibration adds ties that shave the AUC slightly)."""
    rows = []
    for split, table in scored.items():
        quarter = table["ctx_issue_d"].dt.to_period("Q").astype(str)
        for name, part in table.groupby(quarter):
            metrics = score_metrics(part["default"], part["raw_score"])
            rows.append(
                {
                    "quarter": name,
                    "sample": SAMPLE_NAMES[split],
                    "applicants": len(part),
                    "default_rate": part["default"].mean(),
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                }
            )
    return pd.DataFrame(rows).sort_values("quarter", ignore_index=True)


def plot_groups(groups, model_name, path):
    """Three panels per group: approval rate, default rate among approved (against the 8%
    target) and calibration gap (mean predicted PD minus actual default rate)."""
    group_types = groups["group_type"].unique()
    heights = [(groups["group_type"] == g).sum() for g in group_types]
    fig, axes = plt.subplots(
        len(group_types),
        3,
        figsize=(15, 9),
        gridspec_kw={"height_ratios": heights},
        sharex="col",
    )
    for row, group_type in zip(axes, group_types, strict=True):
        part = groups[groups["group_type"] == group_type].iloc[::-1]
        row[0].barh(part["group"], part["approval_rate"] * 100, color="#4C78A8")
        row[1].barh(part["group"], part["default_rate_approved"] * 100, color="#54A24B")
        row[1].axvline(APPROVED_DEFAULT_TARGET * 100, color="grey", ls="--", lw=0.8)
        row[2].barh(part["group"], part["calibration_gap"] * 100, color="#F58518")
        row[2].axvline(0, color="black", lw=0.8)
        for x in (-3, 3):
            row[2].axvline(x, color="grey", ls="--", lw=0.8)
        row[0].set_ylabel(group_type.replace("_", " "))
    axes[0][0].set_title("Approval rate (%)")
    axes[0][1].set_title("Default rate among approved (%)")
    axes[0][2].set_title("Calibration gap: mean PD minus default rate")
    axes[-1][0].set_xlabel("% of applicants approved")
    axes[-1][1].set_xlabel(
        f"% defaulted (dashed = {APPROVED_DEFAULT_TARGET:.0%} target)"
    )
    axes[-1][2].set_xlabel("percentage points (dashed = +/-3)")
    fig.suptitle(f"Fairness check by group, test set 2015 H2 ({model_name})")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_quarters(quarters, model_name, path):
    """ROC AUC, PR AUC and default rate per issue quarter, with train (in-sample),
    validation and test shaded separately."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(quarters["quarter"], quarters["roc_auc"], "o-", label="ROC AUC")
    ax.plot(quarters["quarter"], quarters["pr_auc"], "s-", label="PR AUC")
    ax.plot(
        quarters["quarter"],
        quarters["default_rate"],
        ":",
        color="grey",
        label="default rate",
    )
    start = 0
    for sample, colour in zip(
        SAMPLE_NAMES.values(), ["grey", "#4C78A8", "#F58518"], strict=True
    ):
        count = (quarters["sample"] == sample).sum()
        ax.axvspan(start - 0.5, start + count - 0.5, color=colour, alpha=0.12)
        ax.text(start - 0.3, 0.95, sample, fontsize=8)
        start += count
    ax.set_ylim(0, 1)
    ax.set(
        xlabel="Issue quarter",
        ylabel="Score",
        title=f"AUC and default rate by issue quarter ({model_name})",
    )
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="center left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-base",
        default=".",
        help="folder with data/processed/loans.parquet (repo) or data/loans.parquet (Drive)",
    )
    parser.add_argument(
        "--model-base", default=".", help="folder with models/index.json"
    )
    parser.add_argument("--reports", default="reports", help="where to write outputs")
    args = parser.parse_args()

    with open(f"{args.model_base}/models/index.json") as f:
        model_id = json.load(f)["default"]
    model, calibrator, metadata = load_model_folder(args.model_base, model_id)
    name = metadata["display_name"]
    scored = {
        split: score_split(args.data_base, split, model, calibrator, metadata)
        for split in SAMPLE_NAMES
    }

    groups = fairness_groups(scored["test"])
    groups.round(4).to_csv(f"{args.reports}/fairness_groups.csv", index=False)
    plot_groups(groups, name, f"{args.reports}/figures/fairness_groups.png")

    quarters = metrics_by_quarter(scored)
    quarters.round(4).to_csv(f"{args.reports}/fairness_by_quarter.csv", index=False)
    plot_quarters(quarters, name, f"{args.reports}/figures/fairness_by_quarter.png")

    pd.set_option("display.width", 200)
    print(groups.round(3).to_string(index=False))
    print(quarters.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
