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
from utils.validation_outputs import save_confusion_matrix


SEED = 42
WEIGHTS = [(round(w, 1), round(1.0 - w, 1)) for w in np.arange(0.0, 1.01, 0.1)]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare shared-feature and model-specific-feature ablations, "
            "then save only the best validation ensemble submission."
        )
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
    output_dir = PROJECT_ROOT / output_root / f"model_specific_ablation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def clone_baseline():
    return deepcopy(EXPERIMENTS["preprocess_all"])


def make_shared_feature_specs():
    baseline = clone_baseline()
    return [
        ("shared_baseline", clone_baseline(), True),
        ("shared_no_text", {**clone_baseline(), "use_text": False}, True),
        ("shared_no_type_effectiveness", {**clone_baseline(), "exclude_type_effectiveness": True}, True),
        ("shared_no_derived", {**clone_baseline(), "add_engineered_features": False}, True),
        ("shared_core_derived", {**clone_baseline(), "derived_feature_mode": "core"}, True),
        (
            "shared_tfidf_bigram_sublinear_500",
            {
                **clone_baseline(),
                "text_max_features": 500,
                "text_ngram_range": (1, 2),
                "text_sublinear_tf": True,
            },
            True,
        ),
        (
            "shared_tfidf_bigram_sublinear_1000",
            {
                **clone_baseline(),
                "text_max_features": 1000,
                "text_ngram_range": (1, 2),
                "text_sublinear_tf": True,
            },
            True,
        ),
        ("shared_no_oversampling", baseline, False),
    ]


def make_dt_feature_specs():
    baseline = clone_baseline()
    common = {
        **baseline,
        "scale_numeric": False,
        "use_text": False,
        "use_categorical": True,
    }
    return [
        (
            "dt_raw",
            {
                **deepcopy(common),
                "add_engineered_features": False,
            },
        ),
        (
            "dt_all_derived",
            {
                **deepcopy(common),
                "add_engineered_features": True,
                "derived_feature_mode": "all",
            },
        ),
        (
            "dt_tree_specific_derived",
            {
                **deepcopy(common),
                "add_engineered_features": True,
                "derived_feature_mode": "tree",
            },
        ),
    ]


def make_mlp_feature_specs():
    baseline = clone_baseline()
    common = {
        **baseline,
        "scale_numeric": True,
        "use_text": True,
        "use_categorical": True,
    }
    return [
        (
            "mlp_raw",
            {
                **deepcopy(common),
                "add_engineered_features": False,
            },
        ),
        (
            "mlp_all_derived",
            {
                **deepcopy(common),
                "add_engineered_features": True,
                "derived_feature_mode": "all",
            },
        ),
        (
            "mlp_specific_derived",
            {
                **deepcopy(common),
                "add_engineered_features": True,
                "derived_feature_mode": "mlp",
            },
        ),
    ]


def make_scenarios():
    scenarios = []
    for name, preprocess_options, balance_mlp in make_shared_feature_specs():
        scenarios.append(
            {
                "scenario_group": "shared_features",
                "scenario": name,
                "dt_feature_set": name,
                "mlp_feature_set": name,
                "dt_preprocess_options": preprocess_options,
                "mlp_preprocess_options": preprocess_options,
                "balance_mlp": balance_mlp,
            }
        )

    for dt_name, dt_options in make_dt_feature_specs():
        for mlp_name, mlp_options in make_mlp_feature_specs():
            scenarios.append(
                {
                    "scenario_group": "model_specific_features",
                    "scenario": f"{dt_name}__{mlp_name}",
                    "dt_feature_set": dt_name,
                    "mlp_feature_set": mlp_name,
                    "dt_preprocess_options": dt_options,
                    "mlp_preprocess_options": mlp_options,
                    "balance_mlp": True,
                }
            )
    return scenarios


def make_dataset(preprocess_options):
    return PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": preprocess_options,
        }
    )


def preprocess_key(preprocess_options):
    return json.dumps(preprocess_options, sort_keys=True, default=str)


def split_indices(labels, validation_size):
    indices = np.arange(len(labels))
    train_indices, valid_indices = train_test_split(
        indices,
        test_size=validation_size,
        stratify=labels,
        random_state=SEED,
    )
    return train_indices, valid_indices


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


def evaluate_pred(y_true, pred):
    return {
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "accuracy": accuracy_score(y_true, pred),
    }


def get_dt_config():
    return {
        "max_depth": 7,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
        "random_state": SEED,
        "class_weight": "balanced",
    }


def get_mlp_config(epochs):
    return {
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


def fit_dt_candidate(preprocess_options, labels, train_indices, valid_indices, cache):
    key = preprocess_key(preprocess_options)
    if key in cache:
        return cache[key]

    dataset = make_dataset(preprocess_options)
    x_train = dataset.dt_train_data[train_indices]
    x_valid = dataset.dt_train_data[valid_indices]
    y_train = labels[train_indices]
    y_valid = labels[valid_indices]

    model = DecisionTreeClassifier(**get_dt_config())
    model.fit(x_train, y_train)
    valid_prob = align_proba(model.predict_proba(x_valid), model.classes_, len(dataset.class_label_map))
    valid_eval = evaluate_pred(y_valid, np.argmax(valid_prob, axis=1))

    result = {
        "dataset": dataset,
        "model": model,
        "valid_prob": valid_prob,
        "macro_f1": valid_eval["macro_f1"],
        "accuracy": valid_eval["accuracy"],
        "num_features": dataset.dt_train_data.shape[1],
        "preprocess_options": preprocess_options,
    }
    cache[key] = result
    return result


def fit_mlp_candidate(preprocess_options, balance_mlp, labels, train_indices, valid_indices, epochs, cache):
    key = f"{preprocess_key(preprocess_options)}__balance={balance_mlp}"
    if key in cache:
        return cache[key]

    dataset = make_dataset(preprocess_options)
    x_train = dataset.mlp_train_data[train_indices]
    x_valid = dataset.mlp_train_data[valid_indices]
    y_train = labels[train_indices]
    y_valid = labels[valid_indices]

    if balance_mlp:
        x_train, y_train = balance_training_data(x_train, y_train)

    model = MLPClassifier(**get_mlp_config(epochs))
    model.fit(x_train, y_train)
    valid_prob = align_proba(model.predict_proba(x_valid), model.classes_, len(dataset.class_label_map))
    valid_eval = evaluate_pred(y_valid, np.argmax(valid_prob, axis=1))

    result = {
        "dataset": dataset,
        "model": model,
        "valid_prob": valid_prob,
        "macro_f1": valid_eval["macro_f1"],
        "accuracy": valid_eval["accuracy"],
        "num_features": dataset.mlp_train_data.shape[1],
        "preprocess_options": preprocess_options,
        "balance_mlp": balance_mlp,
    }
    cache[key] = result
    return result


def evaluate_ensemble(y_valid, dt_prob, mlp_prob, dt_weight, mlp_weight):
    prob = (dt_weight * dt_prob + mlp_weight * mlp_prob) / (dt_weight + mlp_weight)
    pred = np.argmax(prob, axis=1)
    return evaluate_pred(y_valid, pred)


def predict_valid_ensemble(best_row):
    prob = (
        best_row["dt_weight"] * best_row["dt_result"]["valid_prob"]
        + best_row["mlp_weight"] * best_row["mlp_result"]["valid_prob"]
    ) / (best_row["dt_weight"] + best_row["mlp_weight"])
    return np.argmax(prob, axis=1)


def predict_test_ensemble(best_row):
    best_dt = best_row["dt_result"]
    best_mlp = best_row["mlp_result"]
    num_classes = len(best_dt["dataset"].class_label_map)
    dt_prob = align_proba(
        best_dt["model"].predict_proba(best_dt["dataset"].dt_test_data),
        best_dt["model"].classes_,
        num_classes,
    )
    mlp_prob = align_proba(
        best_mlp["model"].predict_proba(best_mlp["dataset"].mlp_test_data),
        best_mlp["model"].classes_,
        num_classes,
    )
    prob = (
        best_row["dt_weight"] * dt_prob + best_row["mlp_weight"] * mlp_prob
    ) / (best_row["dt_weight"] + best_row["mlp_weight"])
    return np.argmax(prob, axis=1)


def write_submission(output_dir, best_row, pred):
    dataset = best_row["dt_result"]["dataset"]
    label_map_inv = {v: k for k, v in dataset.class_label_map.items()}
    result = pd.DataFrame(
        {
            "id": dataset.test_ids,
            "primary_type": [label_map_inv[int(label)] for label in pred],
        }
    )
    submission_path = output_dir / "submission.csv"
    result.to_csv(submission_path, index=False)
    return submission_path


def row_for_csv(row, rank):
    output = {
        key: value
        for key, value in row.items()
        if key not in {"dt_result", "mlp_result", "dt_preprocess_options", "mlp_preprocess_options"}
    }
    output["rank"] = rank
    output["dt_preprocess_options"] = json.dumps(row["dt_preprocess_options"], ensure_ascii=False, default=str)
    output["mlp_preprocess_options"] = json.dumps(row["mlp_preprocess_options"], ensure_ascii=False, default=str)
    return output


def main():
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    output_dir = make_output_dir(args.output_root)
    baseline_dataset = make_dataset(EXPERIMENTS["preprocess_all"])
    labels = baseline_dataset.train_labels
    train_indices, valid_indices = split_indices(labels, args.validation_size)
    y_valid = labels[valid_indices]

    dt_cache = {}
    mlp_cache = {}
    result_rows = []
    scenarios = make_scenarios()
    for scenario in tqdm(scenarios, desc="Shared/model-specific ablations"):
        dt_result = fit_dt_candidate(
            scenario["dt_preprocess_options"],
            labels,
            train_indices,
            valid_indices,
            dt_cache,
        )
        mlp_result = fit_mlp_candidate(
            scenario["mlp_preprocess_options"],
            scenario["balance_mlp"],
            labels,
            train_indices,
            valid_indices,
            args.epochs,
            mlp_cache,
        )
        for dt_weight, mlp_weight in WEIGHTS:
            ensemble_eval = evaluate_ensemble(
                y_valid,
                dt_result["valid_prob"],
                mlp_result["valid_prob"],
                dt_weight,
                mlp_weight,
            )
            result_rows.append(
                {
                    "scenario_group": scenario["scenario_group"],
                    "scenario": scenario["scenario"],
                    "dt_feature_set": scenario["dt_feature_set"],
                    "mlp_feature_set": scenario["mlp_feature_set"],
                    "shared_features": scenario["scenario_group"] == "shared_features",
                    "balance_mlp": scenario["balance_mlp"],
                    "dt_weight": dt_weight,
                    "mlp_weight": mlp_weight,
                    "dt_macro_f1": dt_result["macro_f1"],
                    "dt_accuracy": dt_result["accuracy"],
                    "mlp_macro_f1": mlp_result["macro_f1"],
                    "mlp_accuracy": mlp_result["accuracy"],
                    "ensemble_macro_f1": ensemble_eval["macro_f1"],
                    "ensemble_accuracy": ensemble_eval["accuracy"],
                    "dt_num_features": dt_result["num_features"],
                    "mlp_num_features": mlp_result["num_features"],
                    "dt_preprocess_options": scenario["dt_preprocess_options"],
                    "mlp_preprocess_options": scenario["mlp_preprocess_options"],
                    "dt_result": dt_result,
                    "mlp_result": mlp_result,
                }
            )

    result_rows.sort(key=lambda row: (row["ensemble_macro_f1"], row["ensemble_accuracy"]), reverse=True)
    best_row = result_rows[0]

    fieldnames = [
        "rank",
        "scenario_group",
        "scenario",
        "shared_features",
        "dt_feature_set",
        "mlp_feature_set",
        "balance_mlp",
        "dt_weight",
        "mlp_weight",
        "dt_macro_f1",
        "dt_accuracy",
        "mlp_macro_f1",
        "mlp_accuracy",
        "ensemble_macro_f1",
        "ensemble_accuracy",
        "dt_num_features",
        "mlp_num_features",
        "dt_preprocess_options",
        "mlp_preprocess_options",
    ]
    results_path = output_dir / "model_specific_ablation_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(result_rows, start=1):
            writer.writerow({key: row_for_csv(row, rank)[key] for key in fieldnames})

    pred = predict_test_ensemble(best_row)
    submission_path = write_submission(output_dir, best_row, pred)
    save_kaggle_score_template(output_dir, ["submission.csv"])
    valid_pred = predict_valid_ensemble(best_row)
    save_confusion_matrix(
        output_dir,
        y_valid,
        valid_pred,
        best_row["dt_result"]["dataset"].class_label_map,
        "validation_best_ensemble",
    )

    serializable_best = row_for_csv(best_row, 1)
    config = {
        "seed": SEED,
        "epochs": args.epochs,
        "validation_size": args.validation_size,
        "num_scenarios": len(scenarios),
        "num_result_rows": len(result_rows),
        "dt_model_config": get_dt_config(),
        "mlp_model_config": get_mlp_config(args.epochs),
        "best_result": serializable_best,
        "results_file": str(results_path.relative_to(PROJECT_ROOT)),
        "submission_file": str(submission_path.relative_to(PROJECT_ROOT)),
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)

    print(f"Results saved to: {results_path}")
    print(f"Best submission saved to: {submission_path}")
    print(
        "Best row: "
        f"rank=1 group={best_row['scenario_group']} scenario={best_row['scenario']} "
        f"dt_weight={best_row['dt_weight']:.1f} mlp_weight={best_row['mlp_weight']:.1f} "
        f"f1={best_row['ensemble_macro_f1']:.4f} acc={best_row['ensemble_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
