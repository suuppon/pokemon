import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.generate_submission_batch import (
    DT_CONFIG,
    MLP_CONFIG,
    SUBMISSION_PLANS,
    align_proba,
    weighted_predict,
)
from utils.pokemon_feature_builder import PokemonFeatureBuilder, SEED

TARGET_COLUMN = "primary_type"
DATA_TRAIN = PROJECT_ROOT / "data" / "train.csv"

PLAN_OOF_EXPERIMENT = {
    "01_oof_best_no_evochain": "ablation_no_evochain",
    "02_full_dt060": "reference_baseline",
    "03_no_evochain_classification": "ablation_no_evochain_classification",
    "04_no_lookup_dt060": "lookup_no_lookup",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build OOF confusion matrices for submission batch plans."
    )
    parser.add_argument(
        "--batch-dir",
        default="output/submission_batch_20260715_231408",
        help="Submission batch folder to write confusion matrix outputs into.",
    )
    parser.add_argument(
        "--oof-dir",
        default="output/oof_stability_20260714_122358",
        help="Existing OOF predictions folder to reuse when configs match.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true", help="2 folds x 1 repeat smoke run.")
    return parser.parse_args()


def load_train_labels():
    raw_train = pd.read_csv(DATA_TRAIN)
    labels = sorted(raw_train[TARGET_COLUMN].dropna().unique())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    class_names = [label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    y = raw_train[TARGET_COLUMN].map(label_to_id).astype(int).to_numpy()
    return raw_train, y, label_to_id, class_names


def plan_builder_kwargs(plan):
    return {
        "dt_profile": "full",
        "mlp_profile": "full",
        "use_svd": True,
        "tfidf_max_features": 500,
        "svd_components": plan["svd_components"],
        "lookup_mode": plan["lookup_mode"],
        "feature_ablation": plan["feature_ablation"],
    }


def run_plan_oof(raw_train, y, plan, cv, num_classes):
    oof_pred = np.full(len(y), -1, dtype=int)

    for train_idx, valid_idx in cv.split(raw_train, y):
        fold_train = raw_train.iloc[train_idx].reset_index(drop=True)
        fold_valid = raw_train.iloc[valid_idx].reset_index(drop=True)
        y_train = y[train_idx]

        builder = PokemonFeatureBuilder(label_to_id=plan["label_to_id"], **plan_builder_kwargs(plan))
        builder.fit(fold_train, y_train)

        x_dt_train = builder.transform_dt(fold_train, y=y_train, is_train=True)
        x_dt_valid = builder.transform_dt(fold_valid, is_train=False)
        x_mlp_train = builder.transform_mlp(fold_train, y=y_train, is_train=True)
        x_mlp_valid = builder.transform_mlp(fold_valid, is_train=False)

        dt_model = DecisionTreeClassifier(**DT_CONFIG)
        dt_model.fit(x_dt_train, y_train)
        mlp_model = MLPClassifier(**MLP_CONFIG)
        mlp_model.fit(x_mlp_train, y_train)

        dt_prob = align_proba(dt_model.predict_proba(x_dt_valid), dt_model.classes_, num_classes)
        mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_valid), mlp_model.classes_, num_classes)
        pred = weighted_predict(dt_prob, mlp_prob, plan["dt_weight"])
        oof_pred[valid_idx] = pred

    if (oof_pred < 0).any():
        raise RuntimeError(f"OOF predictions incomplete for plan {plan['id']}")
    return oof_pred


def load_oof_predictions(oof_dir):
    path = Path(oof_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    oof_path = path / "oof_predictions.csv"
    if not oof_path.exists():
        return None
    return pd.read_csv(oof_path)


def ensemble_from_saved_oof(oof_df, num_classes, dt_weight):
    dt_prob_cols = [f"dt_prob_{i}" for i in range(num_classes)]
    mlp_prob_cols = [f"mlp_prob_{i}" for i in range(num_classes)]
    dt_prob = oof_df[dt_prob_cols].to_numpy()
    mlp_prob = oof_df[mlp_prob_cols].to_numpy()
    return weighted_predict(dt_prob, mlp_prob, dt_weight)


def save_confusion_matrix(output_dir, y_true, y_pred, class_names, filename_prefix, title):
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    matrix_df.to_csv(output_dir / f"{filename_prefix}_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_prefix}_confusion_matrix.png", dpi=200)
    plt.close(fig)
    return matrix_df


def save_class_metrics(output_dir, y_true, y_pred, class_names, filename_prefix):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    metrics_df = pd.DataFrame(
        {
            "class": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    metrics_df.to_csv(output_dir / f"{filename_prefix}_class_metrics.csv", index=False)
    return metrics_df


def save_overview_grid(output_dir, matrices, class_names, plan_titles):
    n_plans = len(matrices)
    n_cols = 2
    n_rows = (n_plans + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 7 * n_rows))
    axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

    vmax = max(matrix.max() for matrix in matrices.values())
    for ax, (plan_id, matrix) in zip(axes.flatten(), matrices.items()):
        image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(plan_titles[plan_id], fontsize=10)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes.flatten()[len(matrices):]:
        ax.axis("off")

    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6)
    fig.suptitle("Submission Batch OOF Ensemble Confusion Matrices", fontsize=14)
    fig.savefig(output_dir / "submission_batch_confusion_matrix_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    batch_dir = Path(args.batch_dir)
    if not batch_dir.is_absolute():
        batch_dir = PROJECT_ROOT / batch_dir
    output_dir = batch_dir / "oof_confusion_matrices"
    output_dir.mkdir(parents=True, exist_ok=True)

    n_splits = 2 if args.quick else args.n_splits
    n_repeats = 1 if args.quick else args.n_repeats
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=args.seed,
    )

    raw_train, y, label_to_id, class_names = load_train_labels()
    num_classes = len(class_names)
    saved_oof = load_oof_predictions(args.oof_dir)

    summary_rows = []
    overview_matrices = {}
    overview_titles = {}

    for plan in tqdm(SUBMISSION_PLANS, desc="submission batch plans"):
        plan = {**plan, "label_to_id": label_to_id}
        experiment_id = PLAN_OOF_EXPERIMENT.get(plan["id"])
        source = "oof_rerun"

        if saved_oof is not None and experiment_id is not None:
            subset = saved_oof[saved_oof["experiment_id"] == experiment_id].copy()
            if len(subset) == len(raw_train):
                subset = subset.sort_values("sample_idx")
                y_true = subset["y_true"].to_numpy()
                if plan["dt_weight"] == 0.6:
                    y_pred = subset["ensemble_pred"].to_numpy()
                    source = f"reused:{experiment_id}"
                else:
                    y_pred = ensemble_from_saved_oof(subset, num_classes, plan["dt_weight"])
                    source = f"reused_reweighted:{experiment_id}"
            else:
                y_pred = run_plan_oof(raw_train, y, plan, cv, num_classes)
                y_true = y
        else:
            y_pred = run_plan_oof(raw_train, y, plan, cv, num_classes)
            y_true = y

        prefix = plan["id"]
        title = (
            f"{plan['id']} OOF Ensemble CM\n"
            f"macro F1={f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}, "
            f"DT weight={plan['dt_weight']}"
        )
        matrix_df = save_confusion_matrix(
            output_dir,
            y_true,
            y_pred,
            class_names,
            prefix,
            title,
        )
        metrics_df = save_class_metrics(output_dir, y_true, y_pred, class_names, prefix)
        overview_matrices[plan["id"]] = matrix_df.to_numpy()
        overview_titles[plan["id"]] = (
            f"{plan['id']}\nF1={f1_score(y_true, y_pred, average='macro', zero_division=0):.3f}"
        )

        kaggle_score = ""
        kaggle_path = batch_dir / "kaggle_score.csv"
        if kaggle_path.exists():
            scores = pd.read_csv(kaggle_path)
            row = scores[scores["submission_file"] == f"submission_{plan['id']}.csv"]
            if not row.empty and pd.notna(row.iloc[0].get("public_score")):
                kaggle_score = float(row.iloc[0]["public_score"])

        summary_rows.append(
            {
                "plan_id": plan["id"],
                "description": plan["description"],
                "oof_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "min_class_f1": float(metrics_df["f1"].min()),
                "dt_weight": plan["dt_weight"],
                "feature_ablation": plan["feature_ablation"],
                "lookup_mode": plan["lookup_mode"],
                "svd_components": plan["svd_components"],
                "kaggle_public_score": kaggle_score,
                "source": source,
            }
        )

    save_overview_grid(output_dir, overview_matrices, class_names, overview_titles)

    summary_df = pd.DataFrame(summary_rows).sort_values("oof_macro_f1", ascending=False)
    summary_df.to_csv(output_dir / "submission_batch_oof_summary.csv", index=False)

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "batch_dir": str(batch_dir),
                "oof_dir": args.oof_dir,
                "n_splits": n_splits,
                "n_repeats": n_repeats,
                "seed": args.seed,
                "plans": [plan["id"] for plan in SUBMISSION_PLANS],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nSaved confusion matrices to: {output_dir}")
    print(summary_df[["plan_id", "oof_macro_f1", "kaggle_public_score", "source"]].to_string(index=False))


if __name__ == "__main__":
    main()
