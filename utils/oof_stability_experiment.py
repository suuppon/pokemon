import argparse
import json
import random
import sys
import warnings
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datamodule import PokemonDataset
from utils.experiment_args import save_kaggle_score_template
from utils.pokemon_feature_builder import PokemonFeatureBuilder, SEED

TARGET_COLUMN = "primary_type"
DEFAULT_DT_WEIGHT = 0.6

DT_CONFIG = {
    "max_depth": 7,
    "min_samples_split": 5,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "criterion": "entropy",
    "random_state": SEED,
}

BASE_MLP_CONFIG = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 32,
    "solver": "adam",
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="OOF error analysis and stability validation for Pokemon type classification."
    )
    parser.add_argument("--output-root", default="output")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true", help="2 folds x 1 repeat smoke test.")
    parser.add_argument(
        "--baseline-run-config",
        default=None,
        help="Path to a legacy main.py run_config.json (e.g. submissions_20260713_165728).",
    )
    return parser.parse_args()


def load_baseline_run_config(path):
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def create_runtime_config(args):
    if args.baseline_run_config:
        baseline = load_baseline_run_config(args.baseline_run_config)
        return {
            "pipeline": "legacy",
            "baseline_run_config": str(args.baseline_run_config),
            "baseline": baseline,
            "dt_config": sanitize_dt_config(baseline["decision_tree_config"]),
            "default_dt_weight": float(baseline["args"]["dt_weight"]),
            "reference_id": "legacy_reference_baseline",
            "output_prefix": "oof_stability_legacy",
        }
    return {
        "pipeline": "kaggle",
        "baseline_run_config": None,
        "baseline": None,
        "dt_config": DT_CONFIG,
        "default_dt_weight": DEFAULT_DT_WEIGHT,
        "reference_id": "reference_baseline",
        "output_prefix": "oof_stability",
    }


def sanitize_dt_config(dt_config):
    allowed = {
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "class_weight",
        "criterion",
        "random_state",
    }
    return {key: value for key, value in dt_config.items() if key in allowed}


def legacy_mlp_config_from_baseline(mlp_config, overrides=None):
    config = {
        "hidden_layer_sizes": tuple(mlp_config["hidden_layer_sizes"]),
        "activation": "relu",
        "alpha": 1e-4,
        "learning_rate_init": mlp_config.get("lr", 0.001),
        "max_iter": mlp_config.get("max_iter", 600),
        "early_stopping": mlp_config.get("early_stopping", False),
        "random_state": mlp_config.get("random_state", SEED),
        "solver": "adam",
        "batch_size": 32,
        "validation_fraction": mlp_config.get("validation_fraction", 0.1),
        "n_iter_no_change": mlp_config.get("n_iter_no_change", 30),
    }
    if overrides:
        config.update(overrides)
    return config


def balance_training_data(x_train, y_train, seed=SEED):
    classes, counts = np.unique(y_train, return_counts=True)
    max_count = counts.max()
    rng = np.random.default_rng(seed)
    sampled_indices = []
    for cls, count in zip(classes, counts):
        cls_indices = np.where(y_train == cls)[0]
        extra_indices = rng.choice(cls_indices, size=max_count - count, replace=True)
        sampled_indices.extend(cls_indices.tolist())
        sampled_indices.extend(extra_indices.tolist())
    sampled_indices = np.array(sampled_indices)
    rng.shuffle(sampled_indices)
    return x_train[sampled_indices], y_train[sampled_indices]


def make_output_dir(output_root, prefix="oof_stability"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / output_root / f"{prefix}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def read_data():
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    labels = sorted(train[TARGET_COLUMN].dropna().unique())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    y = train[TARGET_COLUMN].map(label_to_id).astype(int).to_numpy()
    class_names = labels
    return train, test, y, label_to_id, class_names


def align_proba(prob, classes, num_classes):
    aligned = np.zeros((prob.shape[0], num_classes), dtype=float)
    for source_idx, class_idx in enumerate(classes):
        aligned[:, int(class_idx)] = prob[:, source_idx]
    return aligned


def weighted_predict(dt_prob, mlp_prob, dt_weight):
    return np.argmax(dt_weight * dt_prob + (1.0 - dt_weight) * mlp_prob, axis=1)


def build_experiment_specs():
    specs = []

    def add_spec(experiment_id, group, description, builder_kwargs, mlp_overrides=None, tags=None):
        mlp_config = {**BASE_MLP_CONFIG, "random_state": SEED, "early_stopping": True, "max_iter": 500}
        if mlp_overrides:
            mlp_config.update(mlp_overrides)
        specs.append(
            {
                "experiment_id": experiment_id,
                "pipeline": "kaggle",
                "group": group,
                "description": description,
                "builder_kwargs": {
                    "dt_profile": "full",
                    "mlp_profile": "full",
                    "tfidf_max_features": 500,
                    **builder_kwargs,
                },
                "mlp_config": mlp_config,
                "tags": tags or [],
            }
        )

    add_spec(
        "reference_baseline",
        "baseline",
        "Full features, fold-safe lookup, default MLP",
        {"lookup_mode": "fold_safe", "feature_ablation": "full", "use_svd": True, "svd_components": 30},
        tags=["oof_reference", "weight_sweep_source"],
    )

    for lookup_mode, exp_id in [
        ("none", "lookup_no_lookup"),
        ("fold_safe", "lookup_fold_safe"),
        ("loo", "lookup_loo"),
    ]:
        if exp_id == "lookup_fold_safe":
            continue
        add_spec(
            exp_id,
            "lookup",
            f"Lookup mode: {lookup_mode}",
            {"lookup_mode": lookup_mode, "feature_ablation": "full", "use_svd": True, "svd_components": 30},
        )

    for ablation, exp_id in [
        ("full", "ablation_full"),
        ("no_lookup", "ablation_no_lookup"),
        ("no_evochain", "ablation_no_evochain"),
        ("no_classification", "ablation_no_classification"),
        ("no_evochain_classification", "ablation_no_evochain_classification"),
    ]:
        if ablation in {"full", "no_lookup"}:
            continue
        lookup_mode = "none" if ablation == "no_lookup" else "fold_safe"
        add_spec(
            exp_id,
            "ablation",
            f"Feature ablation: {ablation}",
            {
                "lookup_mode": lookup_mode,
                "feature_ablation": ablation,
                "use_svd": True,
                "svd_components": 30,
            },
        )

    add_spec(
        "mlp_keyword_only",
        "mlp",
        "Keyword counts only, no TF-IDF SVD",
        {"lookup_mode": "fold_safe", "feature_ablation": "full", "use_svd": False},
    )
    for components in [10, 20, 30, 50]:
        add_spec(
            f"mlp_svd_{components}",
            "mlp",
            f"SVD components = {components}",
            {
                "lookup_mode": "fold_safe",
                "feature_ablation": "full",
                "use_svd": True,
                "svd_components": components,
            },
        )
    add_spec(
        "mlp_es_false_500",
        "mlp",
        "early_stopping=False, max_iter=500",
        {"lookup_mode": "fold_safe", "feature_ablation": "full", "use_svd": True, "svd_components": 30},
        mlp_overrides={"early_stopping": False, "max_iter": 500},
    )
    add_spec(
        "mlp_es_false_800",
        "mlp",
        "early_stopping=False, max_iter=800",
        {"lookup_mode": "fold_safe", "feature_ablation": "full", "use_svd": True, "svd_components": 30},
        mlp_overrides={"early_stopping": False, "max_iter": 800},
    )
    for rs in range(5):
        add_spec(
            f"mlp_rs_{rs}",
            "mlp",
            f"MLP random_state={rs}",
            {"lookup_mode": "fold_safe", "feature_ablation": "full", "use_svd": True, "svd_components": 30},
            mlp_overrides={"random_state": rs},
        )

    return dedupe_specs(specs)


def normalize_preprocess_options(preprocess_options):
    options = deepcopy(preprocess_options)
    if isinstance(options.get("text_ngram_range"), list):
        options["text_ngram_range"] = tuple(options["text_ngram_range"])
    return options


def build_legacy_experiment_specs(baseline):
    preprocess_base = normalize_preprocess_options(baseline["preprocess_options"])
    mlp_base = baseline["mlp_config"]
    default_balance = bool(baseline["mlp_train_config"].get("balance_mlp", True))
    specs = []

    def add_spec(
        experiment_id,
        group,
        description,
        preprocess_overrides=None,
        mlp_overrides=None,
        balance_mlp=None,
    ):
        specs.append(
            {
                "experiment_id": experiment_id,
                "pipeline": "legacy",
                "group": group,
                "description": description,
                "preprocess_options": {**preprocess_base, **(preprocess_overrides or {})},
                "dt_config": sanitize_dt_config(baseline["decision_tree_config"]),
                "mlp_config": legacy_mlp_config_from_baseline(mlp_base, mlp_overrides),
                "balance_mlp": default_balance if balance_mlp is None else balance_mlp,
            }
        )

    add_spec(
        "legacy_reference_baseline",
        "baseline",
        "Legacy main.py baseline from run_config (20260713)",
    )
    add_spec("legacy_no_text", "ablation", "Legacy without TF-IDF text", {"use_text": False})
    add_spec(
        "legacy_no_categorical",
        "ablation",
        "Legacy without one-hot categorical",
        {"use_categorical": False},
    )
    add_spec(
        "legacy_no_engineered",
        "ablation",
        "Legacy without add_features engineering",
        {"add_engineered_features": False},
    )
    add_spec("legacy_balance_false", "mlp", "Legacy balance_mlp=False", balance_mlp=False)
    add_spec(
        "legacy_es_true",
        "mlp",
        "Legacy early_stopping=True",
        mlp_overrides={"early_stopping": True},
    )
    add_spec(
        "legacy_es_false_800",
        "mlp",
        "Legacy early_stopping=False, max_iter=800",
        mlp_overrides={"early_stopping": False, "max_iter": 800},
    )
    for rs in range(5):
        add_spec(
            f"legacy_rs_{rs}",
            "mlp",
            f"Legacy MLP random_state={rs}",
            mlp_overrides={"random_state": rs},
        )

    return dedupe_specs(specs)


def build_experiment_specs_for_runtime(runtime_config):
    if runtime_config["pipeline"] == "legacy":
        return build_legacy_experiment_specs(runtime_config["baseline"])
    return build_experiment_specs()


def alias_duplicate_results(summaries, fold_rows, oof_rows, runtime_config):
    if runtime_config["pipeline"] == "legacy":
        return summaries, fold_rows, oof_rows
    aliases = {
        "lookup_fold_safe": "reference_baseline",
        "ablation_full": "reference_baseline",
        "ablation_no_lookup": "lookup_no_lookup",
        "mlp_es_true": "reference_baseline",
    }
    new_summaries = list(summaries)
    new_fold_rows = list(fold_rows)
    new_oof_rows = list(oof_rows)

    for target_id, source_id in aliases.items():
        for row in summaries:
            if row["experiment_id"] == source_id:
                alias_row = {**row, "experiment_id": target_id}
                if target_id.startswith("lookup"):
                    alias_row["group"] = "lookup"
                if target_id.startswith("ablation"):
                    alias_row["group"] = "ablation"
                new_summaries.append(alias_row)
        for row in fold_rows:
            if row["experiment_id"] == source_id:
                new_fold_rows.append({**row, "experiment_id": target_id})
        for row in oof_rows:
            if row["experiment_id"] == source_id:
                new_oof_rows.append({**row, "experiment_id": target_id})
    return new_summaries, new_fold_rows, new_oof_rows


def dedupe_specs(specs):
    seen = set()
    unique = []
    for spec in specs:
        if spec.get("pipeline") == "legacy":
            key = json.dumps(
                {
                    "preprocess": spec["preprocess_options"],
                    "mlp": spec["mlp_config"],
                    "balance_mlp": spec.get("balance_mlp", False),
                },
                sort_keys=True,
                default=str,
            )
        else:
            key = json.dumps(
                {
                    "builder": spec["builder_kwargs"],
                    "mlp": spec["mlp_config"],
                },
                sort_keys=True,
                default=str,
            )
        if key not in seen:
            seen.add(key)
            unique.append(spec)
    return unique


def run_fold(raw_train, y, train_idx, valid_idx, spec, label_to_id, num_classes, fold_number, repeat_number, runtime_config):
    if spec.get("pipeline") == "legacy":
        return run_fold_legacy(
            raw_train,
            y,
            train_idx,
            valid_idx,
            spec,
            num_classes,
            fold_number,
            repeat_number,
            runtime_config["default_dt_weight"],
        )

    fold_train = raw_train.iloc[train_idx].reset_index(drop=True)
    fold_valid = raw_train.iloc[valid_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_valid = y[valid_idx]

    builder = PokemonFeatureBuilder(label_to_id=label_to_id, **spec["builder_kwargs"])
    builder.fit(fold_train, y_train)

    x_dt_train = builder.transform_dt(fold_train, y=y_train, is_train=True)
    x_dt_valid = builder.transform_dt(fold_valid, is_train=False)
    x_mlp_train = builder.transform_mlp(fold_train, y=y_train, is_train=True)
    x_mlp_valid = builder.transform_mlp(fold_valid, is_train=False)

    dt_model = DecisionTreeClassifier(**runtime_config["dt_config"])
    dt_model.fit(x_dt_train, y_train)
    dt_prob = align_proba(dt_model.predict_proba(x_dt_valid), dt_model.classes_, num_classes)
    dt_pred = np.argmax(dt_prob, axis=1)

    mlp_model = MLPClassifier(**spec["mlp_config"])
    mlp_model.fit(x_mlp_train, y_train)
    mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_valid), mlp_model.classes_, num_classes)
    mlp_pred = np.argmax(mlp_prob, axis=1)

    ens_prob = runtime_config["default_dt_weight"] * dt_prob + (1.0 - runtime_config["default_dt_weight"]) * mlp_prob
    ens_pred = np.argmax(ens_prob, axis=1)

    return {
        "sample_idx": valid_idx,
        "fold_number": fold_number,
        "repeat_number": repeat_number,
        "y_true": y_valid,
        "dt_pred": dt_pred,
        "mlp_pred": mlp_pred,
        "ensemble_pred": ens_pred,
        "dt_prob": dt_prob,
        "mlp_prob": mlp_prob,
        "fold_macro_f1_dt": f1_score(y_valid, dt_pred, average="macro", zero_division=0),
        "fold_macro_f1_mlp": f1_score(y_valid, mlp_pred, average="macro", zero_division=0),
        "fold_macro_f1_ensemble": f1_score(y_valid, ens_pred, average="macro", zero_division=0),
        "dt_class_f1": f1_score(y_valid, dt_pred, average=None, labels=np.arange(num_classes), zero_division=0),
        "mlp_class_f1": f1_score(y_valid, mlp_pred, average=None, labels=np.arange(num_classes), zero_division=0),
        "ensemble_class_f1": f1_score(y_valid, ens_pred, average=None, labels=np.arange(num_classes), zero_division=0),
    }


def run_fold_legacy(raw_train, y, train_idx, valid_idx, spec, num_classes, fold_number, repeat_number, default_dt_weight):
    fold_train = raw_train.iloc[train_idx].reset_index(drop=True)
    fold_valid = raw_train.iloc[valid_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_valid = y[valid_idx]

    x_train, x_valid = PokemonDataset.build_legacy_fold_features(
        fold_train,
        fold_valid,
        spec["preprocess_options"],
    )
    x_dt_train = x_train
    x_dt_valid = x_valid
    x_mlp_train = x_train.astype(np.float32)
    x_mlp_valid = x_valid.astype(np.float32)
    y_train_fit = y_train
    if spec.get("balance_mlp"):
        x_mlp_train, y_train_fit = balance_training_data(x_mlp_train, y_train)

    dt_model = DecisionTreeClassifier(**spec["dt_config"])
    dt_model.fit(x_dt_train, y_train)
    dt_prob = align_proba(dt_model.predict_proba(x_dt_valid), dt_model.classes_, num_classes)
    dt_pred = np.argmax(dt_prob, axis=1)

    mlp_model = MLPClassifier(**spec["mlp_config"])
    mlp_model.fit(x_mlp_train, y_train_fit)
    mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_valid), mlp_model.classes_, num_classes)
    mlp_pred = np.argmax(mlp_prob, axis=1)

    ens_prob = default_dt_weight * dt_prob + (1.0 - default_dt_weight) * mlp_prob
    ens_pred = np.argmax(ens_prob, axis=1)

    return {
        "sample_idx": valid_idx,
        "fold_number": fold_number,
        "repeat_number": repeat_number,
        "y_true": y_valid,
        "dt_pred": dt_pred,
        "mlp_pred": mlp_pred,
        "ensemble_pred": ens_pred,
        "dt_prob": dt_prob,
        "mlp_prob": mlp_prob,
        "fold_macro_f1_dt": f1_score(y_valid, dt_pred, average="macro", zero_division=0),
        "fold_macro_f1_mlp": f1_score(y_valid, mlp_pred, average="macro", zero_division=0),
        "fold_macro_f1_ensemble": f1_score(y_valid, ens_pred, average="macro", zero_division=0),
        "dt_class_f1": f1_score(y_valid, dt_pred, average=None, labels=np.arange(num_classes), zero_division=0),
        "mlp_class_f1": f1_score(y_valid, mlp_pred, average=None, labels=np.arange(num_classes), zero_division=0),
        "ensemble_class_f1": f1_score(y_valid, ens_pred, average=None, labels=np.arange(num_classes), zero_division=0),
    }


def run_oof_experiment(raw_train, y, spec, label_to_id, class_names, cv, num_classes, n_splits, runtime_config):
    fold_rows = []
    oof_rows = []

    for fold_number, (train_idx, valid_idx) in enumerate(cv.split(raw_train, y), start=1):
        repeat_number = ((fold_number - 1) // n_splits) + 1
        fold_result = run_fold(
            raw_train,
            y,
            train_idx,
            valid_idx,
            spec,
            label_to_id,
            num_classes,
            fold_number,
            repeat_number,
            runtime_config,
        )
        fold_rows.append(
            {
                "experiment_id": spec["experiment_id"],
                "group": spec["group"],
                "fold_number": fold_number,
                "repeat_number": repeat_number,
                "fold_macro_f1_dt": fold_result["fold_macro_f1_dt"],
                "fold_macro_f1_mlp": fold_result["fold_macro_f1_mlp"],
                "fold_macro_f1_ensemble": fold_result["fold_macro_f1_ensemble"],
            }
        )
        for offset, sample_idx in enumerate(fold_result["sample_idx"]):
            row = {
                "experiment_id": spec["experiment_id"],
                "sample_idx": int(sample_idx),
                "fold_number": fold_number,
                "repeat_number": repeat_number,
                "y_true": int(fold_result["y_true"][offset]),
                "dt_pred": int(fold_result["dt_pred"][offset]),
                "mlp_pred": int(fold_result["mlp_pred"][offset]),
                "ensemble_pred": int(fold_result["ensemble_pred"][offset]),
            }
            for class_idx in range(num_classes):
                row[f"dt_prob_{class_idx}"] = float(fold_result["dt_prob"][offset, class_idx])
                row[f"mlp_prob_{class_idx}"] = float(fold_result["mlp_prob"][offset, class_idx])
            oof_rows.append(row)

    summary = summarize_oof_results(fold_rows, oof_rows, spec, class_names, num_classes, runtime_config)
    return summary, fold_rows, oof_rows


def summarize_oof_results(fold_rows, oof_rows, spec, class_names, num_classes, runtime_config):
    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof_rows)

    def metrics_for_model(pred_col, prefix):
        fold_f1_col = f"fold_macro_f1_{prefix}"
        class_f1_values = []
        for fold_number in sorted(oof_df["fold_number"].unique()):
            fold_subset = oof_df[oof_df["fold_number"] == fold_number]
            class_f1_values.append(
                f1_score(
                    fold_subset["y_true"],
                    fold_subset[pred_col],
                    average=None,
                    labels=np.arange(num_classes),
                    zero_division=0,
                )
            )
        class_f1_matrix = np.vstack(class_f1_values)
        class_f1_mean = class_f1_matrix.mean(axis=0)
        support = oof_df["y_true"].value_counts().reindex(range(num_classes), fill_value=0).to_numpy()

        row = {
            "experiment_id": spec["experiment_id"],
            "group": spec["group"],
            "model": prefix,
            "mean_macro_f1": float(fold_df[fold_f1_col].mean()),
            "std_macro_f1": float(fold_df[fold_f1_col].std(ddof=0)),
            "min_fold_macro_f1": float(fold_df[fold_f1_col].min()),
            "max_fold_macro_f1": float(fold_df[fold_f1_col].max()),
            "stability_score": float(fold_df[fold_f1_col].mean() - 0.5 * fold_df[fold_f1_col].std(ddof=0)),
            "min_class_f1": float(class_f1_mean.min()),
            "rare_class_f1": float(np.mean(np.sort(class_f1_mean)[: max(1, num_classes // 4)])),
        }
        for class_name, class_f1, class_support in zip(class_names, class_f1_mean, support):
            row[f"class_f1_{class_name}"] = float(class_f1)
            row[f"class_support_{class_name}"] = int(class_support)
        return row

    summary_rows = [
        metrics_for_model("dt_pred", "dt"),
        metrics_for_model("mlp_pred", "mlp"),
        metrics_for_model("ensemble_pred", "ensemble"),
    ]
    disagreement = compute_disagreement_stats(oof_df)
    for row in summary_rows:
        row.update(disagreement)
        row["description"] = spec["description"]
        row["pipeline"] = spec.get("pipeline", runtime_config["pipeline"])
        if spec.get("pipeline") == "legacy":
            row["preprocess_options"] = json.dumps(spec["preprocess_options"], sort_keys=True, default=str)
            row["dt_config"] = json.dumps(spec["dt_config"], sort_keys=True, default=str)
            row["balance_mlp"] = spec.get("balance_mlp", False)
        else:
            row["builder_kwargs"] = json.dumps(spec["builder_kwargs"], sort_keys=True, default=str)
        row["mlp_config"] = json.dumps(spec["mlp_config"], sort_keys=True, default=str)
    return summary_rows


def compute_disagreement_stats(oof_df):
    dt_pred = oof_df["dt_pred"].to_numpy()
    mlp_pred = oof_df["mlp_pred"].to_numpy()
    y_true = oof_df["y_true"].to_numpy()
    dt_correct = dt_pred == y_true
    mlp_correct = mlp_pred == y_true
    disagree = dt_pred != mlp_pred
    return {
        "dt_wrong_mlp_correct": int(np.sum((~dt_correct) & mlp_correct)),
        "dt_correct_mlp_wrong": int(np.sum(dt_correct & (~mlp_correct))),
        "both_wrong": int(np.sum((~dt_correct) & (~mlp_correct))),
        "both_correct": int(np.sum(dt_correct & mlp_correct)),
        "disagreement_rate": float(disagree.mean()),
        "complementarity_score": float(
            (np.sum((~dt_correct) & mlp_correct) + np.sum(dt_correct & (~mlp_correct))) / len(oof_df)
        ),
    }


def save_error_analysis(output_dir, oof_df, class_names, num_classes, experiment_id):
    analysis_dir = output_dir / "oof_error_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    for model_name, pred_col in [
        ("dt", "dt_pred"),
        ("mlp", "mlp_pred"),
        ("ensemble", "ensemble_pred"),
    ]:
        y_true = oof_df["y_true"].to_numpy()
        y_pred = oof_df[pred_col].to_numpy()
        labels = list(range(num_classes))

        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
        matrix_df.to_csv(analysis_dir / f"{experiment_id}_{model_name}_confusion_matrix.csv")

        fig, ax = plt.subplots(figsize=(12, 10))
        image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(image, ax=ax)
        ax.set_title(f"{experiment_id} OOF {model_name.upper()} Confusion Matrix")
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        fig.tight_layout()
        fig.savefig(analysis_dir / f"{experiment_id}_{model_name}_confusion_matrix.png", dpi=200)
        plt.close(fig)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
        report_df = pd.DataFrame(
            {
                "class": class_names,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
        report_df.to_csv(analysis_dir / f"{experiment_id}_{model_name}_class_metrics.csv", index=False)

    disagreement = compute_disagreement_stats(oof_df)
    pd.DataFrame([disagreement]).to_csv(analysis_dir / f"{experiment_id}_disagreement_summary.csv", index=False)

    pair_counter = Counter()
    for true_label, dt_pred, mlp_pred in zip(oof_df["y_true"], oof_df["dt_pred"], oof_df["mlp_pred"]):
        if dt_pred != true_label:
            pair_counter[(int(true_label), int(dt_pred))] += 1
        if mlp_pred != true_label:
            pair_counter[(int(true_label), int(mlp_pred))] += 1
    top_pairs = []
    for (true_idx, pred_idx), count in pair_counter.most_common(10):
        top_pairs.append(
            {
                "true_class": class_names[true_idx],
                "predicted_class": class_names[pred_idx],
                "count": count,
            }
        )
    pd.DataFrame(top_pairs).to_csv(analysis_dir / f"{experiment_id}_top_confused_pairs.csv", index=False)


def run_weight_sweep(oof_df, class_names, num_classes):
    dt_prob_cols = [f"dt_prob_{i}" for i in range(num_classes)]
    mlp_prob_cols = [f"mlp_prob_{i}" for i in range(num_classes)]
    dt_prob = oof_df[dt_prob_cols].to_numpy()
    mlp_prob = oof_df[mlp_prob_cols].to_numpy()
    y_true = oof_df["y_true"].to_numpy()

    rows = []
    for dt_weight in np.arange(0.50, 0.801, 0.025):
        pred = weighted_predict(dt_prob, mlp_prob, dt_weight)
        macro_f1 = f1_score(y_true, pred, average="macro", zero_division=0)
        class_f1 = f1_score(y_true, pred, average=None, labels=np.arange(num_classes), zero_division=0)
        row = {
            "dt_weight": round(float(dt_weight), 3),
            "mlp_weight": round(float(1.0 - dt_weight), 3),
            "mean_macro_f1": float(macro_f1),
            "min_class_f1": float(class_f1.min()),
            "rare_class_f1": float(np.mean(np.sort(class_f1)[: max(1, num_classes // 4)])),
        }
        for class_name, value in zip(class_names, class_f1):
            row[f"class_f1_{class_name}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def build_lookup_memorization_table(experiment_summaries, runtime_config):
    if runtime_config["pipeline"] == "legacy":
        return {}
    lookup_rows = {
        row["experiment_id"]: row
        for row in experiment_summaries
        if row["group"] == "lookup" and row["model"] == "ensemble"
    }
    baseline = next(
        (row for row in experiment_summaries if row["experiment_id"] == "reference_baseline" and row["model"] == "ensemble"),
        None,
    )
    penalties = {}
    if baseline and "lookup_loo" in lookup_rows:
        penalties["reference_baseline"] = max(
            0.0,
            float(lookup_rows.get("lookup_loo", {}).get("mean_macro_f1", 0))
            - float(baseline.get("mean_macro_f1", 0)),
        ) * -1 + 0.02
    for exp_id, row in lookup_rows.items():
        gap = 0.0
        if "lookup_loo" in lookup_rows:
            gap = max(0.0, float(lookup_rows["lookup_loo"]["mean_macro_f1"]) - float(row["mean_macro_f1"]))
        penalties[exp_id] = gap + (0.03 if "fold_safe" in exp_id or exp_id == "reference_baseline" else 0.0)
    return penalties


def select_final_experiment(experiment_summaries, weight_sweep_df, memorization_penalties, reference_id):
    ensemble_rows = [row for row in experiment_summaries if row["model"] == "ensemble"]
    best_weight_row = weight_sweep_df.sort_values(
        ["mean_macro_f1", "min_class_f1"],
        ascending=False,
    ).iloc[0]

    selection_rows = []
    for row in ensemble_rows:
        memorization_penalty = memorization_penalties.get(row["experiment_id"], 0.0)
        weight_bonus = (
            float(best_weight_row["mean_macro_f1"])
            if row["experiment_id"] == reference_id
            else float(row["mean_macro_f1"])
        )
        selection_score = (
            float(row["stability_score"])
            + 0.15 * float(row["rare_class_f1"])
            + 0.10 * float(row["complementarity_score"])
            - memorization_penalty
        )
        selection_rows.append(
            {
                **row,
                "memorization_penalty": memorization_penalty,
                "selection_score": selection_score,
                "weight_sweep_best_macro_f1": weight_bonus if row["experiment_id"] == reference_id else np.nan,
            }
        )

    selection_df = pd.DataFrame(selection_rows).sort_values(
        ["selection_score", "mean_macro_f1", "std_macro_f1"],
        ascending=[False, False, True],
    )
    best = selection_df.iloc[0].to_dict()
    best["selected_dt_weight"] = float(best_weight_row["dt_weight"])
    best["selected_mlp_weight"] = float(best_weight_row["mlp_weight"])
    best["weight_sweep_best_macro_f1"] = float(best_weight_row["mean_macro_f1"])
    return best, selection_df


def resolve_spec(specs, experiment_id, runtime_config):
    if runtime_config["pipeline"] == "legacy":
        return next(spec for spec in specs if spec["experiment_id"] == experiment_id), experiment_id
    alias_map = {
        "lookup_fold_safe": "reference_baseline",
        "ablation_full": "reference_baseline",
        "ablation_no_lookup": "lookup_no_lookup",
        "mlp_es_true": "reference_baseline",
    }
    resolved_id = alias_map.get(experiment_id, experiment_id)
    return next(spec for spec in specs if spec["experiment_id"] == resolved_id), resolved_id


def train_final_submission(raw_train, raw_test, y, label_to_id, class_label_map_inv, spec, dt_weight, runtime_config):
    if spec.get("pipeline") == "legacy":
        x_train, x_test = PokemonDataset.build_legacy_fold_features(
            raw_train,
            raw_test,
            spec["preprocess_options"],
        )
        x_mlp_train = x_train.astype(np.float32)
        x_mlp_test = x_test.astype(np.float32)
        y_train_fit = y
        if spec.get("balance_mlp"):
            x_mlp_train, y_train_fit = balance_training_data(x_mlp_train, y)

        dt_model = DecisionTreeClassifier(**spec["dt_config"])
        dt_model.fit(x_train, y)
        mlp_model = MLPClassifier(**spec["mlp_config"])
        mlp_model.fit(x_mlp_train, y_train_fit)

        dt_prob = align_proba(dt_model.predict_proba(x_test), dt_model.classes_, len(label_to_id))
        mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_test), mlp_model.classes_, len(label_to_id))
        pred = weighted_predict(dt_prob, mlp_prob, dt_weight)
        return [class_label_map_inv[int(label)] for label in pred]

    builder = PokemonFeatureBuilder(label_to_id=label_to_id, **spec["builder_kwargs"])
    builder.fit(raw_train, y)

    x_dt_train = builder.transform_dt(raw_train, y=y, is_train=True)
    x_dt_test = builder.transform_dt(raw_test, is_train=False)
    x_mlp_train = builder.transform_mlp(raw_train, y=y, is_train=True)
    x_mlp_test = builder.transform_mlp(raw_test, is_train=False)

    dt_model = DecisionTreeClassifier(**runtime_config["dt_config"])
    dt_model.fit(x_dt_train, y)
    mlp_model = MLPClassifier(**spec["mlp_config"])
    mlp_model.fit(x_mlp_train, y)

    dt_prob = align_proba(dt_model.predict_proba(x_dt_test), dt_model.classes_, len(label_to_id))
    mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_test), mlp_model.classes_, len(label_to_id))
    pred = weighted_predict(dt_prob, mlp_prob, dt_weight)
    pred_labels = [class_label_map_inv[int(label)] for label in pred]
    return pred_labels


def main():
    args = parse_args()
    if args.quick:
        args.n_splits = 2
        args.n_repeats = 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    runtime_config = create_runtime_config(args)
    output_dir = make_output_dir(args.output_root, prefix=runtime_config["output_prefix"])
    raw_train, raw_test, y, label_to_id, class_names = read_data()
    class_label_map_inv = {idx: label for label, idx in label_to_id.items()}
    num_classes = len(label_to_id)
    reference_id = runtime_config["reference_id"]

    cv = RepeatedStratifiedKFold(
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        random_state=args.seed,
    )
    specs = build_experiment_specs_for_runtime(runtime_config)

    all_fold_rows = []
    all_oof_rows = []
    all_summaries = []

    for spec in tqdm(specs, desc="OOF experiments"):
        summary_rows, fold_rows, oof_rows = run_oof_experiment(
            raw_train,
            y,
            spec,
            label_to_id,
            class_names,
            cv,
            num_classes,
            args.n_splits,
            runtime_config,
        )
        all_summaries.extend(summary_rows)
        all_fold_rows.extend(fold_rows)
        all_oof_rows.extend(oof_rows)

    all_summaries, all_fold_rows, all_oof_rows = alias_duplicate_results(
        all_summaries,
        all_fold_rows,
        all_oof_rows,
        runtime_config,
    )

    experiment_results = pd.DataFrame(all_summaries)
    experiment_results.to_csv(output_dir / "experiment_results.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(output_dir / "experiment_fold_results.csv", index=False)
    oof_df = pd.DataFrame(all_oof_rows)
    oof_df.to_csv(output_dir / "oof_predictions.csv", index=False)

    reference_oof = oof_df[oof_df["experiment_id"] == reference_id].copy()
    save_error_analysis(output_dir, reference_oof, class_names, num_classes, reference_id)

    weight_sweep_df = run_weight_sweep(reference_oof, class_names, num_classes)
    weight_sweep_df.to_csv(output_dir / "weight_sweep_results.csv", index=False)

    memorization_penalties = build_lookup_memorization_table(all_summaries, runtime_config)

    best_row, selection_df = select_final_experiment(
        all_summaries,
        weight_sweep_df,
        memorization_penalties,
        reference_id,
    )
    selection_df.to_csv(output_dir / "final_selection_scores.csv", index=False)

    selected_spec, resolved_experiment_id = resolve_spec(specs, best_row["experiment_id"], runtime_config)
    best_row["resolved_experiment_id"] = resolved_experiment_id
    if resolved_experiment_id != reference_id:
        selected_oof = oof_df[oof_df["experiment_id"] == resolved_experiment_id].copy()
        if not selected_oof.empty:
            selected_weight_sweep = run_weight_sweep(selected_oof, class_names, num_classes)
            best_weight = selected_weight_sweep.sort_values(
                ["mean_macro_f1", "min_class_f1"],
                ascending=False,
            ).iloc[0]
            best_row["selected_dt_weight"] = float(best_weight["dt_weight"])
            best_row["selected_mlp_weight"] = float(best_weight["mlp_weight"])
            best_row["weight_sweep_best_macro_f1"] = float(best_weight["mean_macro_f1"])
    pred_labels = train_final_submission(
        raw_train,
        raw_test,
        y,
        label_to_id,
        class_label_map_inv,
        selected_spec,
        best_row["selected_dt_weight"],
        runtime_config,
    )
    submission_path = output_dir / "submission.csv"
    pd.DataFrame({"id": raw_test["id"], TARGET_COLUMN: pred_labels}).to_csv(submission_path, index=False)
    save_kaggle_score_template(output_dir, ["submission.csv"])

    run_config = {
        "pipeline": runtime_config["pipeline"],
        "baseline_run_config": runtime_config["baseline_run_config"],
        "selected_experiment_id": best_row["experiment_id"],
        "resolved_experiment_id": best_row.get("resolved_experiment_id", best_row["experiment_id"]),
        "selected_dt_weight": best_row["selected_dt_weight"],
        "selected_mlp_weight": best_row["selected_mlp_weight"],
        "original_baseline_dt_weight": runtime_config.get("default_dt_weight"),
        "selection_rationale": {
            "mean_macro_f1": best_row["mean_macro_f1"],
            "std_macro_f1": best_row["std_macro_f1"],
            "min_fold_macro_f1": best_row["min_fold_macro_f1"],
            "rare_class_f1": best_row["rare_class_f1"],
            "complementarity_score": best_row["complementarity_score"],
            "memorization_penalty": best_row["memorization_penalty"],
            "selection_score": best_row["selection_score"],
            "weight_sweep_best_macro_f1": best_row["weight_sweep_best_macro_f1"],
        },
        "cv_settings": {
            "n_splits": args.n_splits,
            "n_repeats": args.n_repeats,
            "seed": args.seed,
        },
        "output_files": {
            "experiment_results": "experiment_results.csv",
            "experiment_fold_results": "experiment_fold_results.csv",
            "oof_predictions": "oof_predictions.csv",
            "weight_sweep_results": "weight_sweep_results.csv",
            "final_selection_scores": "final_selection_scores.csv",
            "submission": "submission.csv",
            "oof_error_analysis_dir": "oof_error_analysis/",
        },
    }
    if runtime_config["pipeline"] == "legacy":
        run_config["legacy_baseline"] = runtime_config["baseline"]
        run_config["selected_preprocess_options"] = selected_spec["preprocess_options"]
        run_config["selected_dt_config"] = selected_spec["dt_config"]
        run_config["selected_mlp_config"] = selected_spec["mlp_config"]
        run_config["selected_balance_mlp"] = selected_spec.get("balance_mlp", False)
    else:
        run_config["builder_kwargs"] = selected_spec["builder_kwargs"]
        run_config["mlp_config"] = selected_spec["mlp_config"]
        run_config["dt_config"] = runtime_config["dt_config"]

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False, default=str)

    print(f"Results saved to: {output_dir}")
    print(
        f"Pipeline: {runtime_config['pipeline']} | "
        f"Selected experiment: {best_row['experiment_id']} | "
        f"weight={best_row['selected_dt_weight']:.3f}/{best_row['selected_mlp_weight']:.3f} | "
        f"OOF macro F1={best_row['mean_macro_f1']:.4f} | "
        f"weight-sweep macro F1={best_row['weight_sweep_best_macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
