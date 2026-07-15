import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path


EXPERIMENTS = {
    "preprocess_all": {
        "use_kaggle_feature_builder": True,
        "use_svd": True,
        "tfidf_max_features": 500,
        "svd_components": 30,
        "lookup_mode": "fold_safe",
        "feature_ablation": "full",
    },
    "legacy_preprocess_all": {
        "use_numeric": True,
        "clean_numeric": True,
        "numeric_fill_value": 0,
        "log_transform_skewed": False,
        "scale_numeric": True,
        "scaler": "robust",
        "add_engineered_features": True,
        "add_indicator_features": False,
        "use_categorical": True,
        "categorical_columns": [
            "gen",
            "secondary_type",
            "abilities_0",
            "abilities_1",
            "abilities_hidden",
        ],
        "use_text": True,
        "text_max_features": 300,
        "text_min_df": 2,
        "use_domain_stopwords": False,
        "use_strict_token_filter": False,
        "text_max_df": 1.0,
        "text_ngram_range": (1, 1),
        "text_stop_words": "english",
        "text_sublinear_tf": False,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Kaggle submission files with optional preprocessing."
    )
    parser.add_argument(
        "--experiment",
        choices=["preprocess_all"],
        default="preprocess_all",
        help="Which submission to generate. Default: preprocess_all.",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Shortcut for --experiment preprocess_all.",
    )
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Disable TF-IDF text features for preprocess_all.",
    )
    parser.add_argument(
        "--no-categorical",
        action="store_true",
        help="Disable one-hot categorical features for preprocess_all.",
    )
    parser.add_argument(
        "--no-engineered",
        action="store_true",
        help="Disable add_features() feature engineering for preprocess_all.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=600,
        help="MLP training epochs. Default: 600.",
    )
    parser.add_argument(
        "--ensemble-method",
        choices=["weighted", "confidence", "hard", "mlp_threshold"],
        default="weighted",
        help="Ensemble method. Default: weighted.",
    )
    parser.add_argument(
        "--dt-weight",
        type=float,
        default=0.6,
        help="Decision Tree probability weight for weighted ensemble. Default: 0.6.",
    )
    parser.add_argument(
        "--mlp-weight",
        type=float,
        default=0.4,
        help="MLP probability weight for weighted ensemble. Default: 0.4.",
    )
    parser.add_argument(
        "--mlp-threshold",
        type=float,
        default=0.65,
        help="MLP confidence threshold for mlp_threshold ensemble. Default: 0.65.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Use OOF-selected best config (no_evochain ablation, DT weight 0.525).",
    )
    parser.add_argument(
        "--output-root",
        default="output",
        help="Root output directory. Default: output.",
    )
    return parser.parse_args()


def get_experiment_names(args):
    selected_experiment = "preprocess_all" if args.preprocess else args.experiment
    return [selected_experiment]


def get_preprocess_options(experiment_name, args):
    preprocess_options = deepcopy(EXPERIMENTS[experiment_name])

    if experiment_name == "preprocess_all" and args.final:
        preprocess_options["feature_ablation"] = "no_evochain"

    if experiment_name == "legacy_preprocess_all":
        if args.no_text:
            preprocess_options["use_text"] = False
        if args.no_categorical:
            preprocess_options["use_categorical"] = False
        if args.no_engineered:
            preprocess_options["add_engineered_features"] = False

    return preprocess_options


def make_output_dir(output_root, final=False):
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "final_submission" if final else "submissions"
    output_dir = Path(output_root) / f"{prefix}_{run_timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_kaggle_score_template(output_dir, submission_files):
    score_path = output_dir / "kaggle_score.csv"
    rows = [
        "submission_file,public_score,private_score,submitted_at,notes",
    ]
    rows.extend(f"{submission_file},,,," for submission_file in submission_files)
    score_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def save_run_metadata(
    output_dir,
    args,
    experiment_name,
    preprocess_options,
    decision_tree_config,
    mlp_config,
    mlp_train_config,
    extra_metadata=None,
):
    run_config = {
        "experiment": experiment_name,
        "args": vars(args),
        "preprocess_options": preprocess_options,
        "decision_tree_config": decision_tree_config,
        "mlp_config": mlp_config,
        "mlp_train_config": mlp_train_config,
    }
    if extra_metadata:
        run_config.update(extra_metadata)

    json_path = output_dir / "run_config.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False, default=str)
