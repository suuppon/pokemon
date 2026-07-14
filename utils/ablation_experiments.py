import argparse
import csv
import json
import random
import sys
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datamodule import PokemonDataset
from utils.experiment_args import EXPERIMENTS


SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run preprocessing/model ablation experiments without changing main.py baseline."
    )
    parser.add_argument(
        "--output-root",
        default="output",
        help="Root output directory. Default: output.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=600,
        help="MLP max_iter/epochs. Default: 600.",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Validation fraction. Default: 0.2.",
    )
    return parser.parse_args()


def make_output_dir(output_root):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / output_root / f"ablation_experiments_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_ablation_specs():
    baseline = deepcopy(EXPERIMENTS["preprocess_all"])
    specs = [
        {
            "experiment": "baseline",
            "preprocess_options": deepcopy(baseline),
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "no_text",
            "preprocess_options": {**deepcopy(baseline), "use_text": False},
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "no_type_effectiveness",
            "preprocess_options": {**deepcopy(baseline), "exclude_type_effectiveness": True},
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "no_derived_features",
            "preprocess_options": {**deepcopy(baseline), "add_engineered_features": False},
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "core_derived_only",
            "preprocess_options": {**deepcopy(baseline), "derived_feature_mode": "core"},
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "tfidf_bigram_sublinear_500",
            "preprocess_options": {
                **deepcopy(baseline),
                "text_max_features": 500,
                "text_ngram_range": (1, 2),
                "text_sublinear_tf": True,
            },
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "tfidf_bigram_sublinear_1000",
            "preprocess_options": {
                **deepcopy(baseline),
                "text_max_features": 1000,
                "text_ngram_range": (1, 2),
                "text_sublinear_tf": True,
            },
            "balance_mlp": True,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "no_oversampling",
            "preprocess_options": deepcopy(baseline),
            "balance_mlp": False,
            "weights": [(0.4, 0.6)],
        },
        {
            "experiment": "ensemble_weight_search",
            "preprocess_options": deepcopy(baseline),
            "balance_mlp": True,
            "weights": [(round(w, 1), round(1.0 - w, 1)) for w in np.arange(0.0, 1.01, 0.1)],
        },
    ]
    return specs


def get_model_configs(epochs):
    decision_tree_config = {
        "max_depth": 7,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
        "random_state": SEED,
        "class_weight": "balanced",
    }
    mlp_config = {
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "solver": "adam",
        "alpha": 0.0001,
        "learning_rate_init": 0.001,
        "max_iter": epochs,
        "random_state": SEED,
        "early_stopping": False,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
        "verbose": False,
    }
    return decision_tree_config, mlp_config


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


def evaluate_predictions(y_true, pred):
    return {
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "accuracy": accuracy_score(y_true, pred),
    }


def evaluate_ensemble(y_true, dt_prob, mlp_prob, dt_weight, mlp_weight):
    if dt_weight + mlp_weight == 0:
        raise ValueError("At least one ensemble weight must be positive.")
    prob = (dt_weight * dt_prob + mlp_weight * mlp_prob) / (dt_weight + mlp_weight)
    pred = np.argmax(prob, axis=1)
    return evaluate_predictions(y_true, pred)


def run_single_ablation(spec, args):
    random.seed(SEED)
    np.random.seed(SEED)

    dataset = PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": spec["preprocess_options"],
        }
    )
    num_classes = len(dataset.class_label_map)
    num_features = dataset.mlp_train_data.shape[1]
    decision_tree_config, mlp_config = get_model_configs(args.epochs)

    dt_x_train, dt_x_valid, mlp_x_train, mlp_x_valid, y_train, y_valid = train_test_split(
        dataset.dt_train_data,
        dataset.mlp_train_data,
        dataset.train_labels,
        test_size=args.validation_size,
        stratify=dataset.train_labels,
        random_state=SEED,
    )

    dt_model = DecisionTreeClassifier(**decision_tree_config)
    dt_model.fit(dt_x_train, y_train)
    dt_prob = align_proba(dt_model.predict_proba(dt_x_valid), dt_model.classes_, num_classes)
    dt_eval = evaluate_predictions(y_valid, np.argmax(dt_prob, axis=1))

    if spec["balance_mlp"]:
        mlp_fit_x, mlp_fit_y = balance_training_data(mlp_x_train, y_train)
    else:
        mlp_fit_x, mlp_fit_y = mlp_x_train, y_train

    mlp_model = MLPClassifier(**mlp_config)
    mlp_model.fit(mlp_fit_x, mlp_fit_y)
    mlp_prob = align_proba(mlp_model.predict_proba(mlp_x_valid), mlp_model.classes_, num_classes)
    mlp_eval = evaluate_predictions(y_valid, np.argmax(mlp_prob, axis=1))

    rows = []
    for dt_weight, mlp_weight in spec["weights"]:
        ensemble_eval = evaluate_ensemble(y_valid, dt_prob, mlp_prob, dt_weight, mlp_weight)
        rows.append(
            {
                "experiment": spec["experiment"],
                "num_features": num_features,
                "use_text": spec["preprocess_options"].get("use_text", False),
                "exclude_type_effectiveness": spec["preprocess_options"].get("exclude_type_effectiveness", False),
                "add_engineered_features": spec["preprocess_options"].get("add_engineered_features", False),
                "derived_feature_mode": spec["preprocess_options"].get("derived_feature_mode", "all"),
                "text_max_features": spec["preprocess_options"].get("text_max_features"),
                "text_ngram_range": spec["preprocess_options"].get("text_ngram_range"),
                "text_sublinear_tf": spec["preprocess_options"].get("text_sublinear_tf"),
                "balance_mlp": spec["balance_mlp"],
                "dt_weight": dt_weight,
                "mlp_weight": mlp_weight,
                "dt_macro_f1": dt_eval["macro_f1"],
                "dt_accuracy": dt_eval["accuracy"],
                "mlp_macro_f1": mlp_eval["macro_f1"],
                "mlp_accuracy": mlp_eval["accuracy"],
                "ensemble_macro_f1": ensemble_eval["macro_f1"],
                "ensemble_accuracy": ensemble_eval["accuracy"],
            }
        )
    return rows


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    output_dir = make_output_dir(args.output_root)

    all_rows = []
    specs = get_ablation_specs()
    for spec in tqdm(specs, desc="Ablation experiments"):
        all_rows.extend(run_single_ablation(spec, args))

    all_rows.sort(key=lambda row: row["ensemble_macro_f1"], reverse=True)
    for rank, row in enumerate(all_rows, start=1):
        row["rank"] = rank

    fieldnames = [
        "rank",
        "experiment",
        "num_features",
        "use_text",
        "exclude_type_effectiveness",
        "add_engineered_features",
        "derived_feature_mode",
        "text_max_features",
        "text_ngram_range",
        "text_sublinear_tf",
        "balance_mlp",
        "dt_weight",
        "mlp_weight",
        "dt_macro_f1",
        "dt_accuracy",
        "mlp_macro_f1",
        "mlp_accuracy",
        "ensemble_macro_f1",
        "ensemble_accuracy",
    ]
    results_path = output_dir / "ablation_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fieldnames} for row in all_rows])

    with (output_dir / "ablation_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epochs": args.epochs,
                "validation_size": args.validation_size,
                "seed": SEED,
                "baseline_preprocess_options": EXPERIMENTS["preprocess_all"],
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(f"Ablation results saved to: {results_path}")
    print("Top ablation rows:")
    for row in all_rows[:10]:
        print(
            f"rank={row['rank']} experiment={row['experiment']} "
            f"ensemble_f1={row['ensemble_macro_f1']:.4f} "
            f"ensemble_acc={row['ensemble_accuracy']:.4f} "
            f"dt_weight={row['dt_weight']:.1f} mlp_weight={row['mlp_weight']:.1f}"
        )


if __name__ == "__main__":
    main()
