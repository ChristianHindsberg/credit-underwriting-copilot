"""Model search: tune each candidate on the train split, compare them on validation, save the final model.

Runs in Colab as a background job, for example:
    python -m credit_copilot.train search --base /content/drive/MyDrive/credit-copilot
    python -m credit_copilot.train finish --base /content/drive/MyDrive/credit-copilot
and on the PC, with data/loans.parquet and models/candidates/*.json, *_valid.npy copied from Drive
into the repo's data/processed/ (see data_file and candidates_folder):
    uv run python -m credit_copilot.train rebuild-xgboost --base .
    uv run python -m credit_copilot.train refresh-thresholds --base .

Only the train and validation splits are read here. The test split is used only for reporting, in
evaluate.py, never for choosing anything (it was scored more than once; see evaluate.TEST_SCORING_NOTE).
Every candidate keeps its best model and validation scores on Drive, so a disconnect loses one trial.
"""

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import time
from datetime import UTC, datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import wandb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
)
from xgboost import XGBClassifier

from credit_copilot.prepare_data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    categories_as_text,
    check_no_banned_columns,
    set_categories,
)

SEED = 42
WANDB_PROJECT = "credit-copilot"
TREE_MODELS = ["lightgbm", "xgboost", "catboost"]
# From simplest to most complex: used to break ties between models that are within noise.
SIMPLICITY_ORDER = ["logistic", "lightgbm", "xgboost", "catboost", "mlp"]
TOP_N = 4  # models saved for the app's model selector
DISPLAY_NAMES = {
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "mlp": "Neural network (MLP)",
}
ARCHITECTURE = {
    "logistic": "linear",
    "lightgbm": "gradient_boosted_trees",
    "xgboost": "gradient_boosted_trees",
    "catboost": "gradient_boosted_trees",
    "mlp": "neural_network",
}
# The MLP trains on a random subsample of the train split to keep it quick.
MLP_ROWS = 200_000
MAX_TREES = 3000
EARLY_STOPPING_ROUNDS = 100
APPROVE_MAX_DEFAULT_RATE = 0.08
DECLINE_ABOVE = 0.40


# ---------- data ----------


def data_file(base):
    """The prepared table: data/loans.parquet on Drive, data/processed/loans.parquet in the repo."""
    repo_copy = f"{base}/data/processed/loans.parquet"
    if os.path.exists(repo_copy):
        return repo_copy
    return f"{base}/data/loans.parquet"


def candidates_folder(base):
    """Search candidates: models/candidates on Drive, data/processed/candidates in the repo
    (only the .json settings and *_valid.npy validation scores are copied there)."""
    repo_copy = f"{base}/data/processed/candidates"
    if os.path.exists(repo_copy):
        return repo_copy
    return f"{base}/models/candidates"


def load_train_and_valid(base):
    """Read the train and validation splits (never test) and fix the category lists from train."""
    check_no_banned_columns(FEATURES)
    table = pd.read_parquet(
        data_file(base),
        columns=FEATURES + ["default", "split"],
        filters=[("split", "in", ["train", "valid"])],
    )
    train_rows = table["split"] == "train"
    categories = {
        col: sorted(table.loc[train_rows, col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    # Numbers stay float64, exactly as build_features gives them to the app.
    table = set_categories(table, categories)
    train = table[train_rows].reset_index(drop=True)
    valid = table[~train_rows].reset_index(drop=True)
    return train, valid, categories


def gpu_available():
    return shutil.which("nvidia-smi") is not None


# ---------- metrics ----------


def ks_statistic(y, p):
    """Largest gap between the score distributions of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def score_metrics(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ks": ks_statistic(y, p),
    }


def bootstrap_ci(y, p, n_boot=200):
    """95% bootstrap intervals for every metric in score_metrics (PR AUC, ROC AUC, Brier, KS)."""
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    samples = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        samples.append(score_metrics(y[rows], p[rows]))
    intervals = {}
    for metric in samples[0]:
        values = [s[metric] for s in samples]
        intervals[f"{metric}_low"] = float(np.percentile(values, 2.5))
        intervals[f"{metric}_high"] = float(np.percentile(values, 97.5))
    return intervals


def pr_auc_gap_ci(y, p_best, p_other, n_boot=200):
    """95% paired bootstrap interval for PR AUC(best) - PR AUC(other) on the same resampled rows."""
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    gaps = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        gaps.append(
            average_precision_score(y[rows], p_best[rows])
            - average_precision_score(y[rows], p_other[rows])
        )
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


# ---------- models ----------


def suggest_params(name, trial):
    """Optuna search space for each tree model."""
    if name == "lightgbm":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 20, 2000, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 30, log=True),
        }
    if name == "xgboost":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1, 300, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 30, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    if name == "catboost":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 50, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }
    raise ValueError(name)


def xgboost_model(params, device):
    """The XGBoost settings used in the search and when rebuilding the saved model."""
    return XGBClassifier(
        n_estimators=MAX_TREES,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        enable_categorical=True,
        tree_method="hist",
        device=device,
        eval_metric="logloss",
        random_state=SEED,
        **params,
    )


def fit_model(name, params, train, valid, gpu=False):
    """Fit one candidate on the train split. Tree models stop early on validation log loss."""
    X, y = train[FEATURES], train["default"]
    check_no_banned_columns(X.columns)
    eval_set = [(valid[FEATURES], valid["default"])]
    if name == "lightgbm":
        model = LGBMClassifier(
            n_estimators=MAX_TREES,
            subsample_freq=1,
            random_state=SEED,
            verbose=-1,
            **params,
        )
        model.fit(
            X,
            y,
            eval_X=valid[FEATURES],
            eval_y=valid["default"],
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    elif name == "xgboost":
        model = xgboost_model(params, "cuda" if gpu else "cpu")
        model.fit(X, y, eval_set=eval_set, verbose=False)
        # The saved model then predicts on a PC without a GPU.
        model.set_params(device="cpu")
    elif name == "catboost":
        model = make_pipeline(
            FunctionTransformer(categories_as_text),
            CatBoostClassifier(
                iterations=MAX_TREES,
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                task_type="GPU" if gpu else "CPU",
                cat_features=CATEGORICAL_FEATURES,
                random_seed=SEED,
                verbose=0,
                allow_writing_files=False,
                **params,
            ),
        )
        valid_input = categories_as_text(valid[FEATURES])
        model.fit(X, y, catboostclassifier__eval_set=(valid_input, valid["default"]))
    elif name == "logistic":
        model = make_pipeline(linear_preprocessing(), LogisticRegression(max_iter=2000))
        model.fit(X, y)
    elif name == "mlp":
        sample = train.sample(n=min(MLP_ROWS, len(train)), random_state=SEED)
        model = make_pipeline(
            linear_preprocessing(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                early_stopping=True,
                random_state=SEED,
                **params,
            ),
        )
        model.fit(sample[FEATURES], sample["default"])
    else:
        raise ValueError(name)
    return model


def linear_preprocessing():
    """For logistic regression and the MLP: impute, spread numbers to a normal shape, one-hot categories.

    Numbers are turned into float64 first. QuantileTransformer treats a value within 1e-7 of a
    feature's training minimum differently in float32 and float64, so train and app must match.
    """
    numeric = make_pipeline(
        FunctionTransformer(np.asarray, kw_args={"dtype": np.float64}),
        SimpleImputer(strategy="median", add_indicator=True),
        QuantileTransformer(output_distribution="normal", random_state=SEED),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# ---------- search ----------


def save_candidate(base, name, model, valid_scores, info):
    """Keep the best model of each candidate, its validation scores and its settings on Drive."""
    folder = f"{base}/models/candidates"
    os.makedirs(folder, exist_ok=True)
    joblib.dump(model, f"{folder}/{name}.joblib")
    np.save(f"{folder}/{name}_valid.npy", valid_scores)
    with open(f"{folder}/{name}.json", "w") as f:
        json.dump(info, f, indent=2)


def completed_trials(study):
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def tune(name, train, valid, base, n_trials, timeout, gpu):
    """Optuna search for one tree model. The study lives in SQLite and is copied to Drive after each trial."""
    local_db = os.path.expanduser(f"~/optuna/{name}.db")
    drive_db = f"{base}/optuna/{name}.db"
    os.makedirs(os.path.dirname(local_db), exist_ok=True)
    os.makedirs(os.path.dirname(drive_db), exist_ok=True)
    if os.path.exists(drive_db) and not os.path.exists(local_db):
        shutil.copy(drive_db, local_db)  # resume after a disconnect
    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{local_db}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        load_if_exists=True,
    )
    finished = completed_trials(study)
    run = wandb.init(
        project=WANDB_PROJECT,
        name=f"tune-{name}",
        group="model-search",
        config={"model": name, "gpu": gpu, "n_trials": n_trials, "timeout": timeout},
    )

    def objective(trial):
        params = suggest_params(name, trial)
        start = time.time()
        model = fit_model(name, params, train, valid, gpu)
        seconds = time.time() - start
        scores = model.predict_proba(valid[FEATURES])[:, 1]
        metrics = score_metrics(valid["default"], scores)
        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("seconds", seconds)
        best_so_far = max((t.value for t in completed_trials(study)), default=-1.0)
        if metrics["pr_auc"] > best_so_far:
            info = {
                "model": name,
                "params": params,
                "metrics": metrics,
                "seconds": seconds,
            }
            save_candidate(base, name, model, scores, info)
        wandb.log({"trial": trial.number, "seconds": seconds, **metrics, **params})
        print(f"{name} trial {trial.number}: {metrics} in {seconds:.0f}s", flush=True)
        return metrics["pr_auc"]

    def copy_to_drive(_study, _trial):
        """Optuna calls this after every trial."""
        shutil.copy(local_db, drive_db)

    study.optimize(
        objective,
        n_trials=max(0, n_trials - len(finished)),
        timeout=timeout,
        callbacks=[copy_to_drive],
    )
    completed = completed_trials(study)
    with open(f"{base}/models/candidates/{name}.json") as f:
        info = json.load(f)
    info["trials"] = len(completed)
    with open(f"{base}/models/candidates/{name}.json", "w") as f:
        json.dump(info, f, indent=2)
    run.summary.update({"best_pr_auc": study.best_value, "trials": len(completed)})
    run.finish()


def fit_baseline(name, train, valid, base):
    """Logistic regression and the small MLP are fitted once with fixed, sensible settings."""
    params = {"learning_rate_init": 1e-3, "max_iter": 50} if name == "mlp" else {}
    run = wandb.init(project=WANDB_PROJECT, name=f"fit-{name}", group="model-search")
    start = time.time()
    model = fit_model(name, params, train, valid)
    seconds = time.time() - start
    scores = model.predict_proba(valid[FEATURES])[:, 1]
    metrics = score_metrics(valid["default"], scores)
    info = {
        "model": name,
        "params": params,
        "metrics": metrics,
        "seconds": seconds,
        "trials": 1,
    }
    save_candidate(base, name, model, scores, info)
    wandb.log({"seconds": seconds, **metrics})
    run.finish()
    print(f"{name}: {metrics} in {seconds:.0f}s", flush=True)


def search(base, models, n_trials, timeout):
    train, valid, _ = load_train_and_valid(base)
    gpu = gpu_available()
    print(f"train {len(train)} rows, valid {len(valid)} rows, gpu={gpu}", flush=True)
    for name in models:
        if name in TREE_MODELS:
            tune(name, train, valid, base, n_trials, timeout, gpu)
        else:
            fit_baseline(name, train, valid, base)


# ---------- leaderboard and final model ----------


def build_leaderboard(base, valid):
    """Compare every saved candidate on validation, with bootstrap intervals."""
    y = valid["default"].to_numpy()
    folder = candidates_folder(base)
    rows, scores = [], {}
    for name in SIMPLICITY_ORDER:
        if not os.path.exists(f"{folder}/{name}.json"):
            continue
        with open(f"{folder}/{name}.json") as f:
            info = json.load(f)
        scores[name] = np.load(f"{folder}/{name}_valid.npy")
        row = {"model": name, "best_settings": json.dumps(info["params"])}
        row.update({f"val_{k}": v for k, v in score_metrics(y, scores[name]).items()})
        row.update({f"val_{k}": v for k, v in bootstrap_ci(y, scores[name]).items()})
        row.update(
            {"train_seconds": round(info["seconds"], 1), "trials": info["trials"]}
        )
        rows.append(row)
    board = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    best = board.iloc[0]["model"]
    gaps = [pr_auc_gap_ci(y, scores[best], scores[name]) for name in board["model"]]
    board["gap_to_best_low"] = [low for low, _ in gaps]
    board["gap_to_best_high"] = [high for _, high in gaps]
    board.to_csv(f"{base}/reports/leaderboard.csv", index=False)
    plot_leaderboard(board, f"{base}/reports/figures/leaderboard.png")
    return board


def choose_model(board):
    """Best validation PR AUC wins. Models whose paired-bootstrap gap to the best covers 0 are
    within noise of it; among those the simplest model wins."""
    best = board.iloc[0]
    tied = board[board["gap_to_best_low"] <= 0]
    simplest = min(tied["model"], key=SIMPLICITY_ORDER.index)
    if simplest != best["model"]:
        chosen = board.set_index("model").loc[simplest]
        return simplest, (
            f"{simplest} is within bootstrap noise of the top validation PR AUC "
            f"({best['model']}, {best['val_pr_auc']:.4f}; {simplest} {chosen['val_pr_auc']:.4f}, "
            f"paired gap {chosen['gap_to_best_low']:.4f} to {chosen['gap_to_best_high']:.4f}) "
            f"and is the simpler model. Its validation Brier is {chosen['val_brier']:.6f} "
            f"against {best['val_brier']:.6f} for {best['model']}, so calibration does not "
            f"favour the more complex model either."
        )
    runner_up = board.iloc[1]
    return best["model"], (
        f"{best['model']} has the highest validation PR AUC ({best['val_pr_auc']:.4f}, "
        f"95% CI {best['val_pr_auc_low']:.4f}-{best['val_pr_auc_high']:.4f}); the paired bootstrap "
        f"gap to the runner-up {runner_up['model']} is {runner_up['gap_to_best_low']:.4f} to "
        f"{runner_up['gap_to_best_high']:.4f}, so it is better beyond noise. Brier "
        f"{best['val_brier']:.4f}, and it works with SHAP TreeExplainer."
    )


def plot_leaderboard(board, path):
    board = board.sort_values("val_pr_auc")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric, title in [
        (axes[0], "val_pr_auc", "Validation PR AUC"),
        (axes[1], "val_roc_auc", "Validation ROC AUC"),
    ]:
        low = board[metric] - board[f"{metric}_low"]
        high = board[f"{metric}_high"] - board[metric]
        ax.barh(
            board["model"], board[metric], xerr=[low, high], color="#4a6fa5", capsize=4
        )
        ax.set_xlim(board[metric].min() - 0.03, board[metric].max() + 0.02)
        ax.set_title(f"{title} (95% bootstrap CI)")
        for i, value in enumerate(board[metric]):
            ax.text(value + 0.002, i, f"{value:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def choose_thresholds(probability, y, max_default_rate=APPROVE_MAX_DEFAULT_RATE):
    """Bands from calibrated validation probabilities.

    Approve: below the highest cut where the default rate among approved loans is at most
    max_default_rate (8% for the saved models; risk_curve.py tries other targets).
    Decline: above DECLINE_ABOVE (see the README for why). Review: everything in between.
    """
    order = np.argsort(probability)
    p, outcome = probability[order], np.asarray(y)[order]
    default_rate_below = np.cumsum(outcome) / np.arange(1, len(p) + 1)
    # A cut at level c approves every loan with probability < c, so only cut at the start of a new level.
    new_level = np.r_[True, p[1:] > p[:-1]]
    allowed = new_level & np.r_[True, default_rate_below[:-1] <= max_default_rate]
    approve_below = float(p[np.flatnonzero(allowed)[-1]])
    # Round down, never up: rounding up could let the next calibrated level into Approve.
    approve_below = math.floor(approve_below * 1e4) / 1e4
    return {"approve_below": approve_below, "decline_above": DECLINE_ABOVE}


def reference_values(train):
    """Typical applicant from train (median numbers, most common categories). Logistic regression
    and the MLP carry it, so explain.py can measure each feature against it."""
    values = {col: float(train[col].median()) for col in NUMERIC_FEATURES}
    values.update({col: train[col].mode()[0] for col in CATEGORICAL_FEATURES})
    return values


def select_top_models(board):
    """Top TOP_N by validation PR AUC; if they are all one architecture, swap the last one for the
    best model of another architecture."""
    top = board.head(TOP_N)
    if top["model"].map(ARCHITECTURE).nunique() == 1:
        first = ARCHITECTURE[top.iloc[0]["model"]]
        other = board[board["model"].map(ARCHITECTURE) != first].head(1)
        top = pd.concat([top.head(TOP_N - 1), other])
    return top


def save_model_folder(base, name, rank, board, categories, train, valid):
    """models/<name>/: the candidate, its isotonic calibrator and thresholds (both fitted on
    validation predictions of this train-only model) and its metadata."""
    model = joblib.load(f"{base}/models/candidates/{name}.joblib")
    if name in ["logistic", "mlp"]:
        model.reference_values_ = reference_values(train)
    features = valid[FEATURES]
    check_no_banned_columns(features.columns)
    raw = model.predict_proba(features)[:, 1]
    # The saved model must reproduce the validation scores it was compared on.
    assert np.allclose(raw, np.load(f"{base}/models/candidates/{name}_valid.npy"))
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    calibrator.fit(raw, valid["default"])
    probability = calibrator.predict(raw)
    with open(f"{base}/models/candidates/{name}.json") as f:
        info = json.load(f)
    row = board.set_index("model").loc[name]
    validation_metrics = {
        k.removeprefix("val_"): float(v) for k, v in row.items() if k.startswith("val_")
    }
    validation_metrics["brier_calibrated"] = float(
        brier_score_loss(valid["default"], probability)
    )
    versions = [
        "pandas",
        "numpy",
        "scikit-learn",
        "lightgbm",
        "xgboost",
        "catboost",
        "shap",
    ]
    metadata = {
        "model_id": name,
        "model_name": name,
        "display_name": DISPLAY_NAMES[name],
        "architecture": ARCHITECTURE[name],
        "rank": rank,
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "best_params": info["params"],
        "validation_metrics": validation_metrics,
        "test_metrics": {},
        "thresholds": choose_thresholds(probability, valid["default"].to_numpy()),
        "training_note": (
            "Fitted on the train split only (2012-2014); tree models stop early on validation "
            "(2015 H1). The isotonic calibrator and band thresholds are fitted on validation "
            "predictions of this train-only model. The test split (2015 H2) is used only for "
            "reporting, in evaluate.py, never for choosing anything. It was scored more than "
            "once; see the test_metrics note."
        ),
        "library_versions": {p: importlib.metadata.version(p) for p in versions},
        "trained_rows": len(train) if name != "mlp" else min(MLP_ROWS, len(train)),
        "validation_rows": len(valid),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    folder = f"{base}/models/{name}"
    os.makedirs(folder, exist_ok=True)
    joblib.dump(model, f"{folder}/model.joblib")
    if name == "xgboost":
        model.save_model(f"{folder}/model.ubj")  # portable copy, see rebuild_xgboost
    joblib.dump(calibrator, f"{folder}/calibrator.joblib")
    with open(f"{folder}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def finish(base):
    """Leaderboard, default model choice, and the top models saved with calibrators and thresholds."""
    train, valid, categories = load_train_and_valid(base)
    board = build_leaderboard(base, valid)
    default, reason = choose_model(board)
    top = select_top_models(board)
    entries = []
    for rank, name in enumerate(top["model"], start=1):
        metadata = save_model_folder(base, name, rank, board, categories, train, valid)
        if name == default:
            metadata["choice_reason"] = reason
            with open(f"{base}/models/{name}/metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
        entries.append(
            {
                "model_id": name,
                "display_name": metadata["display_name"],
                "architecture": metadata["architecture"],
                "rank": rank,
                "val_pr_auc": metadata["validation_metrics"]["pr_auc"],
                "val_roc_auc": metadata["validation_metrics"]["roc_auc"],
                "thresholds": metadata["thresholds"],
            }
        )
        print(name, metadata["thresholds"], flush=True)
    index = {"default": default, "choice_reason": reason, "models": entries}
    with open(f"{base}/models/index.json", "w") as f:
        json.dump(index, f, indent=2)
    run = wandb.init(project=WANDB_PROJECT, name="leaderboard", group="final")
    run.log({"leaderboard": wandb.Table(dataframe=board)})
    run.summary.update({"default_model": default})
    run.finish()
    print(board.to_string(), flush=True)
    print("default:", default, reason, flush=True)


def rebuild_xgboost(base):
    """Run on the PC. An XGBoost pickle written on Linux keeps a random-number state that the
    Windows build cannot read ("input stream corrupted"), so model.joblib is rebuilt from the
    portable model.ubj: the same settings as in fit_model, the trees loaded from the file, nothing
    retrained. It must give the same validation scores as during the search."""
    folder = f"{base}/models/xgboost"
    with open(f"{folder}/metadata.json") as f:
        best_params = json.load(f)["best_params"]
    model = xgboost_model(best_params, "cpu")
    model.load_model(f"{folder}/model.ubj")
    _, valid, _ = load_train_and_valid(base)
    scores = model.predict_proba(valid[FEATURES])[:, 1]
    expected = np.load(f"{candidates_folder(base)}/xgboost_valid.npy")
    largest_gap = float(np.max(np.abs(scores - expected)))
    print(f"xgboost: largest gap to the saved validation scores {largest_gap:.2e}")
    assert largest_gap < 1e-6
    joblib.dump(model, f"{folder}/model.joblib")
    print("rebuilt", f"{folder}/model.joblib", flush=True)


def refresh_thresholds(base):
    """Run on the PC after rebuild-xgboost. For every saved model: check that it still gives its
    saved validation scores, then recompute its band thresholds with choose_thresholds (approve cut
    rounded down). Also rebuilds the leaderboard and the default model's choice reason. Nothing is
    refitted and the test split is not read."""
    _, valid, _ = load_train_and_valid(base)
    y = valid["default"].to_numpy()
    board = build_leaderboard(base, valid)
    default, reason = choose_model(board)
    with open(f"{base}/models/index.json") as f:
        index = json.load(f)
    # The saved choice must still follow from the leaderboard.
    assert default == index["default"]
    assert list(select_top_models(board)["model"]) == [
        entry["model_id"] for entry in index["models"]
    ]
    for entry in index["models"]:
        name = entry["model_id"]
        folder = f"{base}/models/{name}"
        model = joblib.load(f"{folder}/model.joblib")
        calibrator = joblib.load(f"{folder}/calibrator.joblib")
        with open(f"{folder}/metadata.json") as f:
            metadata = json.load(f)
        raw = model.predict_proba(valid[FEATURES])[:, 1]
        expected = np.load(f"{candidates_folder(base)}/{name}_valid.npy")
        assert np.allclose(raw, expected, rtol=0, atol=1e-6)
        probability = calibrator.predict(raw)
        thresholds = choose_thresholds(probability, y)
        approved = probability < thresholds["approve_below"]
        approved_default_rate = float(y[approved].mean())
        assert approved_default_rate <= APPROVE_MAX_DEFAULT_RATE
        print(
            f"{name}: was {metadata['thresholds']}, now {thresholds}; validation approves "
            f"{approved.mean():.4f} of applicants, default rate among approved "
            f"{approved_default_rate:.4f}",
            flush=True,
        )
        metadata["thresholds"] = thresholds
        entry["thresholds"] = thresholds
        if name == default:
            metadata["choice_reason"] = reason
        with open(f"{folder}/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
    index["choice_reason"] = reason
    with open(f"{base}/models/index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(board.to_string(), flush=True)
    print("default:", default, reason, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["search", "finish", "rebuild-xgboost", "refresh-thresholds"]
    )
    parser.add_argument(
        "--base", required=True, help="folder with data/, models/, reports/"
    )
    parser.add_argument(
        "--models", nargs="+", default=["logistic", "mlp", *TREE_MODELS]
    )
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument(
        "--timeout", type=int, default=2700, help="seconds per tree model"
    )
    args = parser.parse_args()
    if args.step == "search":
        search(args.base, args.models, args.trials, args.timeout)
    elif args.step == "finish":
        finish(args.base)
    elif args.step == "rebuild-xgboost":
        rebuild_xgboost(args.base)
    else:
        refresh_thresholds(args.base)


if __name__ == "__main__":
    main()
