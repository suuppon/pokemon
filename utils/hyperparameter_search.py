import argparse
import csv
import json
import random
import sys
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datamodule import PokemonDataset
from utils.experiment_args import EXPERIMENTS, save_kaggle_score_template


SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a compact hyperparameter search for the Pokemon classifier."
    )
    parser.add_argument(
        "--output-root",
        default="output",
        help="Root output directory. Default: output.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many top validation configs should emit submission files. Default: 5.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=600,
        help="MLP max_iter for all candidates. Default: 600.",
    )
    return parser.parse_args()


def make_output_dir(output_root):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / output_root / f"hyperparameter_search_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def balance_training_data(x_train, y_train):
    classes, counts = np.unique(y_train, return_counts=True)
    max_count = counts.max()
    rng = np.random.default_rng(SEED)

    sampled_indices = []
    for cls, count in zip(classes, counts):
        cls_indices = np.where(y_train == cls)[0]
        extra_indices = rng.choice(cls_indices, size=max_count - count, replace=True)
        sampled_indices.extend(cls_indices.tolist())
        sampled_indices.extend(extra_indices.tolist())

    sampled_indices = np.array(sampled_indices)
    rng.shuffle(sampled_indices)
    return x_train[sampled_indices], y_train[sampled_indices]


def align_proba(prob, classes, num_classes):
    aligned = np.zeros((prob.shape[0], num_classes), dtype=float)
    for source_idx, class_idx in enumerate(classes):
        aligned[:, int(class_idx)] = prob[:, source_idx]
    return aligned


def get_dt_grid():
    base = {
        "random_state": SEED,
        "class_weight": "balanced",
    }
    candidates = [
        {"max_depth": 7, "min_samples_split": 5, "min_samples_leaf": 5},
        {"max_depth": 5, "min_samples_split": 5, "min_samples_leaf": 5},
        {"max_depth": 9, "min_samples_split": 5, "min_samples_leaf": 5},
        {"max_depth": 7, "min_samples_split": 5, "min_samples_leaf": 3},
        {"max_depth": 7, "min_samples_split": 5, "min_samples_leaf": 8},
        {"max_depth": 9, "min_samples_split": 2, "min_samples_leaf": 3},
    ]
    return [{**base, **candidate} for candidate in candidates]


def get_mlp_grid(epochs):
    base = {
        "activation": "relu",
        "solver": "adam",
        "max_iter": epochs,
        "random_state": SEED,
        "early_stopping": False,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
        "verbose": False,
    }
    candidates = [
        {"hidden_layer_sizes": (64, 32), "learning_rate_init": 0.001, "alpha": 0.0001},
        {"hidden_layer_sizes": (128, 64), "learning_rate_init": 0.001, "alpha": 0.0001},
        {"hidden_layer_sizes": (64, 32), "learning_rate_init": 0.0005, "alpha": 0.0001},
        {"hidden_layer_sizes": (64, 32), "learning_rate_init": 0.003, "alpha": 0.0001},
        {"hidden_layer_sizes": (128, 64, 32), "learning_rate_init": 0.001, "alpha": 0.0001},
        {"hidden_layer_sizes": (64, 32), "learning_rate_init": 0.001, "alpha": 0.001},
    ]
    return [{**base, **candidate} for candidate in candidates]


def predict_ensemble(dt_prob, mlp_prob, method, dt_weight, mlp_weight, mlp_threshold):
    dt_pred = np.argmax(dt_prob, axis=1)
    mlp_pred = np.argmax(mlp_prob, axis=1)
    weighted_prob = (dt_weight * dt_prob + mlp_weight * mlp_prob) / (dt_weight + mlp_weight)
    weighted_pred = np.argmax(weighted_prob, axis=1)

    if method == "hard":
        return np.where(dt_pred == mlp_pred, mlp_pred, weighted_pred)
    if method == "confidence":
        dt_confidence = np.max(dt_prob, axis=1)
        mlp_confidence = np.max(mlp_prob, axis=1)
        return np.where(mlp_confidence >= dt_confidence, mlp_pred, dt_pred)
    if method == "mlp_threshold":
        mlp_confidence = np.max(mlp_prob, axis=1)
        return np.where(mlp_confidence >= mlp_threshold, mlp_pred, dt_pred)
    return weighted_pred


def save_submission(output_dir, rank, row, dataset, dt_model, mlp_model):
    dt_prob = align_proba(
        dt_model.predict_proba(dataset.dt_test_data),
        dt_model.classes_,
        len(dataset.class_label_map),
    )
    mlp_prob = align_proba(
        mlp_model.predict_proba(dataset.mlp_test_data),
        mlp_model.classes_,
        len(dataset.class_label_map),
    )
    pred = predict_ensemble(
        dt_prob,
        mlp_prob,
        row["ensemble_method"],
        row["dt_weight"],
        row["mlp_weight"],
        row["mlp_threshold"],
    )

    label_map_inv = {v: k for k, v in dataset.class_label_map.items()}
    result = pd.DataFrame(
        {
            "id": dataset.test_ids,
            "primary_type": [label_map_inv[int(label)] for label in pred],
        }
    )
    filename = f"top_{rank}_submission.csv"
    result.to_csv(output_dir / filename, index=False)
    return filename


def main():
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    output_dir = make_output_dir(args.output_root)
    preprocess_options = EXPERIMENTS["preprocess_all"].copy()
    dataset = PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": preprocess_options,
        }
    )
    num_classes = len(dataset.class_label_map)

    dt_x_train, dt_x_valid, mlp_x_train, mlp_x_valid, y_train, y_valid = train_test_split(
        dataset.dt_train_data,
        dataset.mlp_train_data,
        dataset.train_labels,
        test_size=0.2,
        stratify=dataset.train_labels,
        random_state=SEED,
    )
    balanced_mlp_x_train, balanced_y_train = balance_training_data(mlp_x_train, y_train)

    dt_runs = []
    for idx, config in enumerate(tqdm(get_dt_grid(), desc="Decision Tree search"), start=1):
        model = DecisionTreeClassifier(**config)
        model.fit(dt_x_train, y_train)
        valid_prob = align_proba(model.predict_proba(dt_x_valid), model.classes_, num_classes)
        valid_pred = np.argmax(valid_prob, axis=1)
        dt_runs.append(
            {
                "id": f"dt_{idx}",
                "config": config,
                "model": model,
                "valid_prob": valid_prob,
                "valid_f1": f1_score(y_valid, valid_pred, average="macro"),
                "valid_acc": accuracy_score(y_valid, valid_pred),
            }
        )

    mlp_runs = []
    for idx, config in enumerate(tqdm(get_mlp_grid(args.epochs), desc="MLP search"), start=1):
        model = MLPClassifier(**config)
        model.fit(balanced_mlp_x_train, balanced_y_train)
        valid_prob = align_proba(model.predict_proba(mlp_x_valid), model.classes_, num_classes)
        valid_pred = np.argmax(valid_prob, axis=1)
        mlp_runs.append(
            {
                "id": f"mlp_{idx}",
                "config": config,
                "model": model,
                "valid_prob": valid_prob,
                "valid_f1": f1_score(y_valid, valid_pred, average="macro"),
                "valid_acc": accuracy_score(y_valid, valid_pred),
            }
        )

    results = []
    weights = [(round(w, 2), round(1 - w, 2)) for w in np.arange(0.2, 0.81, 0.1)]
    methods = ["weighted", "confidence", "hard", "mlp_threshold"]
    thresholds = [0.55, 0.65, 0.75]

    for dt_run, mlp_run in tqdm(
        list(product(dt_runs, mlp_runs)),
        desc="Ensemble search",
    ):
        for dt_weight, mlp_weight in weights:
            pred = predict_ensemble(
                dt_run["valid_prob"],
                mlp_run["valid_prob"],
                "weighted",
                dt_weight,
                mlp_weight,
                0.65,
            )
            results.append(
                make_result_row(dt_run, mlp_run, "weighted", dt_weight, mlp_weight, 0.65, pred, y_valid)
            )

        for method in ["confidence", "hard"]:
            pred = predict_ensemble(
                dt_run["valid_prob"],
                mlp_run["valid_prob"],
                method,
                0.4,
                0.6,
                0.65,
            )
            results.append(make_result_row(dt_run, mlp_run, method, 0.4, 0.6, 0.65, pred, y_valid))

        for threshold in thresholds:
            pred = predict_ensemble(
                dt_run["valid_prob"],
                mlp_run["valid_prob"],
                "mlp_threshold",
                0.4,
                0.6,
                threshold,
            )
            results.append(make_result_row(dt_run, mlp_run, "mlp_threshold", 0.4, 0.6, threshold, pred, y_valid))

    results.sort(key=lambda row: (row["ensemble_f1"], row["ensemble_acc"]), reverse=True)
    for rank, row in enumerate(results, start=1):
        row["rank"] = rank

    fieldnames = [
        "rank",
        "ensemble_f1",
        "ensemble_acc",
        "ensemble_method",
        "dt_weight",
        "mlp_weight",
        "mlp_threshold",
        "dt_id",
        "dt_f1",
        "dt_acc",
        "dt_config",
        "mlp_id",
        "mlp_f1",
        "mlp_acc",
        "mlp_config",
    ]
    with (output_dir / "search_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in fieldnames})

    model_lookup = {
        "dt": {run["id"]: run["model"] for run in dt_runs},
        "mlp": {run["id"]: run["model"] for run in mlp_runs},
    }
    submission_files = []
    for rank, row in enumerate(results[: args.top_k], start=1):
        filename = save_submission(
            output_dir,
            rank,
            row,
            dataset,
            model_lookup["dt"][row["dt_id"]],
            model_lookup["mlp"][row["mlp_id"]],
        )
        submission_files.append(filename)

    save_kaggle_score_template(output_dir, submission_files)
    with (output_dir / "best_config.json").open("w", encoding="utf-8") as f:
        json.dump(results[0], f, indent=2, ensure_ascii=False, default=str)

    with (output_dir / "search_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "validation_size": 0.2,
                "epochs": args.epochs,
                "preprocess_options": preprocess_options,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(f"Search results saved to: {output_dir / 'search_results.csv'}")
    print("Top validation configs:")
    for row in results[: min(args.top_k, 10)]:
        print(
            f"rank={row['rank']} f1={row['ensemble_f1']:.4f} "
            f"acc={row['ensemble_acc']:.4f} method={row['ensemble_method']} "
            f"dt_weight={row['dt_weight']} mlp={row['mlp_id']} dt={row['dt_id']}"
        )


def make_result_row(dt_run, mlp_run, method, dt_weight, mlp_weight, threshold, pred, y_valid):
    return {
        "rank": None,
        "ensemble_f1": f1_score(y_valid, pred, average="macro"),
        "ensemble_acc": accuracy_score(y_valid, pred),
        "ensemble_method": method,
        "dt_weight": dt_weight,
        "mlp_weight": mlp_weight,
        "mlp_threshold": threshold,
        "dt_id": dt_run["id"],
        "dt_f1": dt_run["valid_f1"],
        "dt_acc": dt_run["valid_acc"],
        "dt_config": dt_run["config"],
        "mlp_id": mlp_run["id"],
        "mlp_f1": mlp_run["valid_f1"],
        "mlp_acc": mlp_run["valid_acc"],
        "mlp_config": mlp_run["config"],
    }


if __name__ == "__main__":
    main()
