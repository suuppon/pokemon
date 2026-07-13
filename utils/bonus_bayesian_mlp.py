from datetime import datetime
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from datamodule import PokemonDataset
from utils.experiment_args import EXPERIMENTS, save_kaggle_score_template


SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Bonus Bayesian-prior MLP experiment.")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--prior-strength", type=float, default=1.0)
    parser.add_argument("--dt-weight", type=float, default=0.4)
    parser.add_argument("--mlp-weight", type=float, default=0.6)
    parser.add_argument("--output-root", default="output")
    return parser.parse_args()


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


def get_class_prior(y_train, num_classes):
    counts = np.bincount(y_train, minlength=num_classes).astype(float)
    return counts / counts.sum()


def apply_bayesian_prior(probabilities, class_prior, prior_strength):
    adjusted = probabilities * np.power(class_prior, prior_strength)
    adjusted_sum = adjusted.sum(axis=1, keepdims=True)
    return adjusted / np.clip(adjusted_sum, 1e-12, None)


def build_mlp(num_classes, epochs):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        learning_rate_init=0.001,
        max_iter=epochs,
        random_state=SEED,
        early_stopping=False,
        n_iter_no_change=30,
        verbose=True,
    )


def build_decision_tree():
    return DecisionTreeClassifier(
        max_depth=7,
        min_samples_split=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
    )


def align_proba(probabilities, classes, num_classes):
    aligned = np.zeros((probabilities.shape[0], num_classes), dtype=float)
    for source_idx, class_idx in enumerate(classes):
        aligned[:, int(class_idx)] = probabilities[:, source_idx]
    return aligned


def weighted_ensemble(first_prob, second_prob, first_weight, second_weight):
    total_weight = first_weight + second_weight
    return (first_weight * first_prob + second_weight * second_prob) / total_weight


def confidence_ensemble(first_prob, second_prob):
    first_pred = np.argmax(first_prob, axis=1)
    second_pred = np.argmax(second_prob, axis=1)
    first_confidence = np.max(first_prob, axis=1)
    second_confidence = np.max(second_prob, axis=1)
    return np.where(first_confidence >= second_confidence, first_pred, second_pred)


def print_score(name, y_true, probabilities_or_pred):
    if probabilities_or_pred.ndim == 2:
        pred = np.argmax(probabilities_or_pred, axis=1)
    else:
        pred = probabilities_or_pred

    print(f"===================== {name} =====================")
    print(f"F1 Score: {f1_score(y_true, pred, average='macro'):.4f}")
    print(f"Accuracy: {accuracy_score(y_true, pred):.4f}")


def save_submission(output_dir, file_name, test_ids, predictions, class_label_map_inv):
    predicted_labels = [
        class_label_map_inv[int(pred)]
        for pred in tqdm(predictions, desc=f"Saving {file_name}")
    ]
    submission = pd.DataFrame(
        {"id": test_ids, "primary_type": predicted_labels}
    )
    submission_path = output_dir / file_name
    submission.to_csv(submission_path, index=False)
    print(f"Predictions saved to {submission_path}")


def save_bonus_metadata(output_dir, args):
    run_config = {
        "script": "bonus_bayesian_mlp",
        "args": vars(args),
        "preprocess_options": EXPERIMENTS["preprocess_all"],
        "mlp_config": {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": args.epochs,
            "early_stopping": False,
            "n_iter_no_change": 30,
        },
        "decision_tree_config": {
            "max_depth": 7,
            "min_samples_split": 5,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "random_state": SEED,
        },
        "outputs": [
            "submission_bayesian_mlp.csv",
            "submission_bayesian_mlp_decision_tree_weighted.csv",
            "submission_bayesian_mlp_mlp_weighted.csv",
            "submission_bayesian_mlp_mlp_confidence.csv",
        ],
    }

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False, default=str)


def main():
    args = parse_args()

    dataset_config = {
        "label_column": "primary_type",
        "preprocess_options": EXPERIMENTS["preprocess_all"],
    }
    dataset = PokemonDataset(config=dataset_config)
    num_classes = len(dataset.class_label_map)

    dt_x_train, dt_x_valid, x_train, x_valid, y_train, y_valid = train_test_split(
        dataset.dt_train_data,
        dataset.mlp_train_data,
        dataset.train_labels,
        test_size=0.2,
        stratify=dataset.train_labels,
        random_state=SEED,
    )

    class_prior = get_class_prior(y_train, num_classes)
    balanced_x_train, balanced_y_train = balance_training_data(x_train, y_train)

    mlp_model = build_mlp(num_classes, args.epochs)
    mlp_model.fit(balanced_x_train, balanced_y_train)

    decision_tree = build_decision_tree()
    decision_tree.fit(dt_x_train, y_train)

    valid_mlp_prob = align_proba(
        mlp_model.predict_proba(x_valid),
        mlp_model.classes_,
        num_classes,
    )
    valid_bayes_prob = apply_bayesian_prior(
        valid_mlp_prob,
        class_prior,
        args.prior_strength,
    )
    valid_dt_prob = align_proba(
        decision_tree.predict_proba(dt_x_valid),
        decision_tree.classes_,
        num_classes,
    )

    valid_bayes_dt_prob = weighted_ensemble(
        valid_dt_prob,
        valid_bayes_prob,
        args.dt_weight,
        args.mlp_weight,
    )
    valid_bayes_mlp_prob = weighted_ensemble(
        valid_mlp_prob,
        valid_bayes_prob,
        0.5,
        0.5,
    )
    valid_bayes_mlp_conf_pred = confidence_ensemble(
        valid_mlp_prob,
        valid_bayes_prob,
    )

    print_score("MLP Only", y_valid, valid_mlp_prob)
    print_score("Bayesian Prior MLP", y_valid, valid_bayes_prob)
    print_score("Bayesian MLP + Decision Tree Weighted", y_valid, valid_bayes_dt_prob)
    print_score("Bayesian MLP + MLP Weighted", y_valid, valid_bayes_mlp_prob)
    print_score("Bayesian MLP + MLP Confidence", y_valid, valid_bayes_mlp_conf_pred)

    test_mlp_prob = align_proba(
        mlp_model.predict_proba(dataset.mlp_test_data),
        mlp_model.classes_,
        num_classes,
    )
    test_bayes_prob = apply_bayesian_prior(
        test_mlp_prob,
        class_prior,
        args.prior_strength,
    )
    test_dt_prob = align_proba(
        decision_tree.predict_proba(dataset.dt_test_data),
        decision_tree.classes_,
        num_classes,
    )
    test_bayes_dt_prob = weighted_ensemble(
        test_dt_prob,
        test_bayes_prob,
        args.dt_weight,
        args.mlp_weight,
    )
    test_bayes_mlp_prob = weighted_ensemble(
        test_mlp_prob,
        test_bayes_prob,
        0.5,
        0.5,
    )
    test_bayes_mlp_conf_pred = confidence_ensemble(
        test_mlp_prob,
        test_bayes_prob,
    )

    class_label_map_inv = {v: k for k, v in dataset.class_label_map.items()}

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_root) / f"bayesian_ensembles_{run_timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_bonus_metadata(output_dir, args)
    output_files = [
        "submission_bayesian_mlp.csv",
        "submission_bayesian_mlp_decision_tree_weighted.csv",
        "submission_bayesian_mlp_mlp_weighted.csv",
        "submission_bayesian_mlp_mlp_confidence.csv",
    ]
    save_kaggle_score_template(output_dir, output_files)

    save_submission(
        output_dir,
        output_files[0],
        dataset.test_ids,
        np.argmax(test_bayes_prob, axis=1),
        class_label_map_inv,
    )
    save_submission(
        output_dir,
        output_files[1],
        dataset.test_ids,
        np.argmax(test_bayes_dt_prob, axis=1),
        class_label_map_inv,
    )
    save_submission(
        output_dir,
        output_files[2],
        dataset.test_ids,
        np.argmax(test_bayes_mlp_prob, axis=1),
        class_label_map_inv,
    )
    save_submission(
        output_dir,
        output_files[3],
        dataset.test_ids,
        test_bayes_mlp_conf_pred,
        class_label_map_inv,
    )


if __name__ == "__main__":
    main()
