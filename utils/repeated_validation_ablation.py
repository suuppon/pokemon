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
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datamodule import PokemonDataset
from utils.experiment_args import EXPERIMENTS, save_kaggle_score_template
from utils.model_specific_ablation import (
    WEIGHTS,
    align_proba,
    balance_training_data,
    evaluate_ensemble,
    fit_dt_candidate,
    fit_mlp_candidate,
    get_dt_config,
    get_mlp_config,
    make_scenarios,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ablation scenarios over repeated stratified validation splits "
            "to estimate validation stability and representativeness."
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
        help="Validation fraction for each repeated split. Default: 0.2.",
    )
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46",
        help="Comma-separated random seeds for repeated stratified holdout.",
    )
    return parser.parse_args()


def make_output_dir(output_root):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / output_root / f"repeated_validation_ablation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def parse_seed_list(seed_text):
    return [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]


def split_indices(labels, validation_size, seed):
    indices = np.arange(len(labels))
    train_indices, valid_indices = train_test_split(
        indices,
        test_size=validation_size,
        stratify=labels,
        random_state=seed,
    )
    return train_indices, valid_indices


def get_feature_representativeness(dataset, valid_indices):
    train_features = np.asarray(dataset.dt_train_data, dtype=float)
    test_features = np.asarray(dataset.dt_test_data, dtype=float)
    valid_features = train_features[valid_indices]

    std = train_features.std(axis=0)
    std[std == 0] = 1.0
    val_vs_train = np.mean(np.abs((valid_features.mean(axis=0) - train_features.mean(axis=0)) / std))
    val_vs_test = np.mean(np.abs((valid_features.mean(axis=0) - test_features.mean(axis=0)) / std))
    return {
        "val_vs_train_mean_abs_smd": float(val_vs_train),
        "val_vs_test_mean_abs_smd": float(val_vs_test),
    }


def get_label_representativeness(labels, valid_indices):
    valid_labels = labels[valid_indices]
    full_classes, full_counts = np.unique(labels, return_counts=True)
    valid_classes, valid_counts = np.unique(valid_labels, return_counts=True)
    valid_count_map = {int(cls): int(count) for cls, count in zip(valid_classes, valid_counts)}
    return {
        "num_classes_in_validation": int(len(valid_classes)),
        "num_total_classes": int(len(full_classes)),
        "min_validation_class_count": int(valid_counts.min()),
        "max_validation_class_count": int(valid_counts.max()),
        "validation_class_counts": {
            int(cls): valid_count_map.get(int(cls), 0) for cls in full_classes
        },
        "full_class_counts": {
            int(cls): int(count) for cls, count in zip(full_classes, full_counts)
        },
    }


def run_one_seed(seed, args, labels, baseline_dataset, scenarios):
    random.seed(seed)
    np.random.seed(seed)
    train_indices, valid_indices = split_indices(labels, args.validation_size, seed)
    y_valid = labels[valid_indices]
    dt_cache = {}
    mlp_cache = {}
    rows = []

    for scenario in tqdm(scenarios, desc=f"seed={seed}", leave=False):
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
            rows.append(
                {
                    "seed": seed,
                    "scenario_group": scenario["scenario_group"],
                    "scenario": scenario["scenario"],
                    "shared_features": scenario["scenario_group"] == "shared_features",
                    "dt_feature_set": scenario["dt_feature_set"],
                    "mlp_feature_set": scenario["mlp_feature_set"],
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
                }
            )

    split_diagnostics = {
        "seed": seed,
        "num_train_rows": int(len(train_indices)),
        "num_validation_rows": int(len(valid_indices)),
        **get_feature_representativeness(baseline_dataset, valid_indices),
        **get_label_representativeness(labels, valid_indices),
    }
    return rows, split_diagnostics


def summarize_results(rows):
    results = pd.DataFrame(rows)
    group_columns = [
        "scenario_group",
        "scenario",
        "shared_features",
        "dt_feature_set",
        "mlp_feature_set",
        "balance_mlp",
        "dt_weight",
        "mlp_weight",
        "dt_num_features",
        "mlp_num_features",
    ]
    summary = (
        results.groupby(group_columns, dropna=False)
        .agg(
            n_splits=("seed", "nunique"),
            dt_macro_f1_mean=("dt_macro_f1", "mean"),
            dt_macro_f1_std=("dt_macro_f1", "std"),
            mlp_macro_f1_mean=("mlp_macro_f1", "mean"),
            mlp_macro_f1_std=("mlp_macro_f1", "std"),
            ensemble_macro_f1_mean=("ensemble_macro_f1", "mean"),
            ensemble_macro_f1_std=("ensemble_macro_f1", "std"),
            ensemble_macro_f1_min=("ensemble_macro_f1", "min"),
            ensemble_macro_f1_max=("ensemble_macro_f1", "max"),
            ensemble_accuracy_mean=("ensemble_accuracy", "mean"),
            ensemble_accuracy_std=("ensemble_accuracy", "std"),
        )
        .reset_index()
    )
    summary["robust_score"] = (
        summary["ensemble_macro_f1_mean"] - summary["ensemble_macro_f1_std"].fillna(0)
    )
    summary = summary.sort_values(
        ["robust_score", "ensemble_macro_f1_mean", "ensemble_accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return results, summary


def find_best_scenario(summary, scenarios):
    best_summary_row = summary.iloc[0].to_dict()
    matching_scenarios = [
        scenario for scenario in scenarios if scenario["scenario"] == best_summary_row["scenario"]
    ]
    if not matching_scenarios:
        raise ValueError(f"Could not find scenario: {best_summary_row['scenario']}")
    return best_summary_row, matching_scenarios[0]


def make_final_submission(output_dir, best_summary_row, best_scenario, labels, args):
    dt_dataset = PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": best_scenario["dt_preprocess_options"],
        }
    )
    mlp_dataset = PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": best_scenario["mlp_preprocess_options"],
        }
    )

    dt_model = DecisionTreeClassifier(**get_dt_config())
    dt_model.fit(dt_dataset.dt_train_data, labels)

    mlp_x_train = mlp_dataset.mlp_train_data
    mlp_y_train = labels
    if best_scenario["balance_mlp"]:
        mlp_x_train, mlp_y_train = balance_training_data(mlp_x_train, mlp_y_train)

    mlp_model = MLPClassifier(**get_mlp_config(args.epochs))
    mlp_model.fit(mlp_x_train, mlp_y_train)

    num_classes = len(dt_dataset.class_label_map)
    dt_prob = align_proba(
        dt_model.predict_proba(dt_dataset.dt_test_data),
        dt_model.classes_,
        num_classes,
    )
    mlp_prob = align_proba(
        mlp_model.predict_proba(mlp_dataset.mlp_test_data),
        mlp_model.classes_,
        num_classes,
    )
    dt_weight = float(best_summary_row["dt_weight"])
    mlp_weight = float(best_summary_row["mlp_weight"])
    pred = np.argmax((dt_weight * dt_prob + mlp_weight * mlp_prob) / (dt_weight + mlp_weight), axis=1)

    label_map_inv = {v: k for k, v in dt_dataset.class_label_map.items()}
    result = pd.DataFrame(
        {
            "id": dt_dataset.test_ids,
            "primary_type": [label_map_inv[int(label)] for label in pred],
        }
    )
    submission_path = output_dir / "submission.csv"
    result.to_csv(submission_path, index=False)
    save_kaggle_score_template(output_dir, ["submission.csv"])

    return submission_path


def write_outputs(output_dir, rows, split_diagnostics, summary, args, seeds, best_summary_row, best_scenario, submission_path):
    repeated_rows_path = output_dir / "repeated_validation_rows.csv"
    split_diagnostics_path = output_dir / "split_representativeness.csv"
    summary_path = output_dir / "repeated_validation_summary.csv"

    pd.DataFrame(rows).to_csv(repeated_rows_path, index=False)
    pd.DataFrame(split_diagnostics).to_csv(split_diagnostics_path, index=False)
    summary.to_csv(summary_path, index=False)

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epochs": args.epochs,
                "validation_size": args.validation_size,
                "seeds": seeds,
                "num_repeated_rows": len(rows),
                "summary_file": str(summary_path.relative_to(PROJECT_ROOT)),
                "rows_file": str(repeated_rows_path.relative_to(PROJECT_ROOT)),
                "split_representativeness_file": str(split_diagnostics_path.relative_to(PROJECT_ROOT)),
                "ranking_note": "ranked by mean ensemble macro F1 minus standard deviation",
                "submission_selection": "best robust repeated-validation row",
                "submission_file": str(submission_path.relative_to(PROJECT_ROOT)),
                "best_summary_row": best_summary_row,
                "best_dt_preprocess_options": best_scenario["dt_preprocess_options"],
                "best_mlp_preprocess_options": best_scenario["mlp_preprocess_options"],
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    return repeated_rows_path, split_diagnostics_path, summary_path


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    seeds = parse_seed_list(args.seeds)
    output_dir = make_output_dir(args.output_root)

    baseline_dataset = PokemonDataset(
        config={
            "label_column": "primary_type",
            "preprocess_options": deepcopy(EXPERIMENTS["preprocess_all"]),
        }
    )
    labels = baseline_dataset.train_labels
    scenarios = make_scenarios()

    all_rows = []
    split_diagnostics = []
    for seed in tqdm(seeds, desc="Repeated validation"):
        rows, diagnostics = run_one_seed(seed, args, labels, baseline_dataset, scenarios)
        all_rows.extend(rows)
        split_diagnostics.append(diagnostics)

    repeated_rows, summary = summarize_results(all_rows)
    best_summary_row, best_scenario = find_best_scenario(summary, scenarios)
    submission_path = make_final_submission(output_dir, best_summary_row, best_scenario, labels, args)
    _, split_diagnostics_path, summary_path = write_outputs(
        output_dir,
        repeated_rows.to_dict(orient="records"),
        split_diagnostics,
        summary,
        args,
        seeds,
        best_summary_row,
        best_scenario,
        submission_path,
    )

    print(f"Repeated validation summary saved to: {summary_path}")
    print(f"Split representativeness saved to: {split_diagnostics_path}")
    print(f"Best robust submission saved to: {submission_path}")
    print("Top robust validation rows:")
    for row in summary.head(10).to_dict(orient="records"):
        print(
            f"rank={row['rank']} scenario={row['scenario']} "
            f"dt_weight={row['dt_weight']:.1f} mlp_weight={row['mlp_weight']:.1f} "
            f"mean_f1={row['ensemble_macro_f1_mean']:.4f} "
            f"std={row['ensemble_macro_f1_std']:.4f} "
            f"robust={row['robust_score']:.4f}"
        )


if __name__ == "__main__":
    main()
