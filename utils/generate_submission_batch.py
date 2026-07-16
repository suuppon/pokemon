import argparse
import json
import random
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datamodule import PokemonDataset
from utils.experiment_args import save_kaggle_score_template
from utils.pokemon_feature_builder import PokemonFeatureBuilder, SEED

TARGET_COLUMN = "primary_type"
DATA_TRAIN = PROJECT_ROOT / "data" / "train.csv"
DATA_TEST = PROJECT_ROOT / "data" / "test.csv"

DT_CONFIG = {
    "max_depth": 7,
    "min_samples_split": 5,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "criterion": "entropy",
    "random_state": SEED,
}

MLP_CONFIG = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 32,
    "max_iter": 500,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
    "random_state": SEED,
    "solver": "adam",
}

BASE_PREPROCESS = {
    "use_kaggle_feature_builder": True,
    "use_svd": True,
    "tfidf_max_features": 500,
    "svd_components": 30,
    "lookup_mode": "fold_safe",
    "feature_ablation": "full",
}

SUBMISSION_PLANS = [
    {
        "id": "01_oof_best_no_evochain",
        "description": "OOF #1: no evochain ablation, DT 0.525",
        "feature_ablation": "no_evochain",
        "lookup_mode": "fold_safe",
        "svd_components": 30,
        "dt_weight": 0.525,
    },
    {
        "id": "02_full_dt060",
        "description": "Full features, DT-heavy 0.6 (previous 115742 style)",
        "feature_ablation": "full",
        "lookup_mode": "fold_safe",
        "svd_components": 30,
        "dt_weight": 0.6,
    },
    {
        "id": "03_no_evochain_classification",
        "description": "OOF #2: drop evochain + classification, DT 0.525",
        "feature_ablation": "no_evochain_classification",
        "lookup_mode": "fold_safe",
        "svd_components": 30,
        "dt_weight": 0.525,
    },
    {
        "id": "04_no_lookup_dt060",
        "description": "No lookup (less memorization), full ablation, DT 0.6",
        "feature_ablation": "full",
        "lookup_mode": "none",
        "svd_components": 30,
        "dt_weight": 0.6,
    },
    {
        "id": "05_no_evochain_dt070_svd50",
        "description": "no evochain + DT 0.7 + SVD 50 dims",
        "feature_ablation": "no_evochain",
        "lookup_mode": "fold_safe",
        "svd_components": 50,
        "dt_weight": 0.7,
    },
]

PLAN_LOOKUP = {plan["id"]: plan for plan in SUBMISSION_PLANS}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate reproducible Pokemon submission CSVs.")
    parser.add_argument(
        "--plan-id",
        choices=list(PLAN_LOOKUP.keys()),
        default=None,
        help="Generate one submission plan only.",
    )
    parser.add_argument("--output-root", default="output")
    parser.add_argument(
        "--verify-dir",
        default=None,
        help="Regenerate plans and compare with an existing submission_batch folder.",
    )
    return parser.parse_args()


def get_plan_command(plan_id):
    return f"python utils/generate_submission_batch.py --plan-id {plan_id}"


def align_proba(prob, classes, num_classes):
    aligned = np.zeros((prob.shape[0], num_classes), dtype=float)
    for source_idx, class_idx in enumerate(classes):
        aligned[:, int(class_idx)] = prob[:, source_idx]
    return aligned


def weighted_predict(dt_prob, mlp_prob, dt_weight):
    return np.argmax(dt_weight * dt_prob + (1.0 - dt_weight) * mlp_prob, axis=1)


def build_features(raw_train, raw_test, y, label_to_id, plan):
    preprocess_options = {
        **BASE_PREPROCESS,
        "feature_ablation": plan["feature_ablation"],
        "lookup_mode": plan["lookup_mode"],
        "svd_components": plan["svd_components"],
    }
    builder = PokemonFeatureBuilder(
        label_to_id=label_to_id,
        dt_profile="full",
        mlp_profile="full",
        use_svd=True,
        tfidf_max_features=500,
        svd_components=plan["svd_components"],
        lookup_mode=plan["lookup_mode"],
        feature_ablation=plan["feature_ablation"],
    )
    builder.fit(raw_train, y)
    return (
        builder.transform_dt(raw_train),
        builder.transform_dt(raw_test),
        builder.transform_mlp(raw_train).astype(np.float32),
        builder.transform_mlp(raw_test).astype(np.float32),
        preprocess_options,
    )


def predict_submission(raw_train, raw_test, y, label_to_id, class_label_map_inv, plan):
    x_dt_train, x_dt_test, x_mlp_train, x_mlp_test, preprocess_options = build_features(
        raw_train,
        raw_test,
        y,
        label_to_id,
        plan,
    )
    dt_model = DecisionTreeClassifier(**DT_CONFIG)
    dt_model.fit(x_dt_train, y)
    mlp_model = MLPClassifier(**MLP_CONFIG)
    mlp_model.fit(x_mlp_train, y)

    dt_prob = align_proba(dt_model.predict_proba(x_dt_test), dt_model.classes_, len(label_to_id))
    mlp_prob = align_proba(mlp_model.predict_proba(x_mlp_test), mlp_model.classes_, len(label_to_id))
    pred = weighted_predict(dt_prob, mlp_prob, plan["dt_weight"])
    labels = [class_label_map_inv[int(label)] for label in pred]
    return labels, preprocess_options


def build_manifest_entry(plan, preprocess_options, output_dir):
    filename = f"submission_{plan['id']}.csv"
    entry = {
        "submission_file": filename,
        "plan_id": plan["id"],
        "description": plan["description"],
        "feature_ablation": plan["feature_ablation"],
        "lookup_mode": plan["lookup_mode"],
        "svd_components": plan["svd_components"],
        "dt_weight": plan["dt_weight"],
        "mlp_weight": round(1.0 - plan["dt_weight"], 3),
        "seed": SEED,
        "train_data": str(DATA_TRAIN.relative_to(PROJECT_ROOT)),
        "test_data": str(DATA_TEST.relative_to(PROJECT_ROOT)),
        "reproduce_command": get_plan_command(plan["id"]),
        "preprocess_options": preprocess_options,
        "dt_config": DT_CONFIG,
        "mlp_config": MLP_CONFIG,
    }
    with (output_dir / f"run_config_{plan['id']}.json").open("w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
    return entry


def write_submission(plan, pred_labels, raw_test, output_dir):
    filename = f"submission_{plan['id']}.csv"
    path = output_dir / filename
    pd.DataFrame({"id": raw_test["id"], TARGET_COLUMN: pred_labels}).to_csv(path, index=False)
    return filename


def load_data():
    raw_train = pd.read_csv(DATA_TRAIN)
    raw_test = pd.read_csv(DATA_TEST)
    labels = sorted(raw_train[TARGET_COLUMN].dropna().unique())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    class_label_map_inv = {idx: label for label, idx in label_to_id.items()}
    y = raw_train[TARGET_COLUMN].map(label_to_id).astype(int).to_numpy()
    return raw_train, raw_test, y, label_to_id, class_label_map_inv


def generate_plans(plans, output_dir):
    raw_train, raw_test, y, label_to_id, class_label_map_inv = load_data()
    manifest = []
    submission_files = []

    for plan in plans:
        print(f"Generating {plan['id']}...")
        pred_labels, preprocess_options = predict_submission(
            raw_train,
            raw_test,
            y,
            label_to_id,
            class_label_map_inv,
            plan,
        )
        submission_files.append(write_submission(plan, pred_labels, raw_test, output_dir))
        manifest.append(build_manifest_entry(plan, preprocess_options, output_dir))

    save_kaggle_score_template(output_dir, submission_files)
    with (output_dir / "batch_manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "submissions": manifest}, f, indent=2, ensure_ascii=False, default=str)
    return manifest


def verify_against_dir(verify_dir):
    verify_path = Path(verify_dir)
    if not verify_path.is_absolute():
        verify_path = PROJECT_ROOT / verify_path
    if not verify_path.exists():
        raise FileNotFoundError(f"Verify directory not found: {verify_path}")

    raw_train, raw_test, y, label_to_id, class_label_map_inv = load_data()
    all_match = True
    for plan in SUBMISSION_PLANS:
        expected_path = verify_path / f"submission_{plan['id']}.csv"
        if not expected_path.exists():
            print(f"[FAIL] missing: {expected_path.name}")
            all_match = False
            continue
        expected = pd.read_csv(expected_path)
        pred_labels, _ = predict_submission(
            raw_train,
            raw_test,
            y,
            label_to_id,
            class_label_map_inv,
            plan,
        )
        regenerated = pd.DataFrame({"id": raw_test["id"], TARGET_COLUMN: pred_labels})
        match = expected.equals(regenerated)
        status = "OK" if match else "FAIL"
        print(f"[{status}] {plan['id']}")
        if not match:
            all_match = False
            diff = expected.merge(regenerated, on="id", suffixes=("_old", "_new"))
            changed = (diff["primary_type_old"] != diff["primary_type_new"]).sum()
            print(f"       {changed} rows differ")
    return all_match


def main():
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    if args.verify_dir:
        ok = verify_against_dir(args.verify_dir)
        if not ok:
            raise SystemExit(1)
        print("All submissions reproduced exactly.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / args.output_root / f"submission_batch_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    plans = [PLAN_LOOKUP[args.plan_id]] if args.plan_id else SUBMISSION_PLANS
    manifest = generate_plans(plans, output_dir)

    print(f"\nSaved to: {output_dir}")
    for item in manifest:
        print(f"  - {item['submission_file']}")
        print(f"    reproduce: {item['reproduce_command']}")


if __name__ == "__main__":
    main()
