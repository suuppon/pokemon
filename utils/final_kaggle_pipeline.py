import argparse
import json
import random
import re
import sys
import warnings
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.experiment_args import save_kaggle_score_template

SEED = 42
EPS = 1e-6
TARGET_COLUMN = "primary_type"
TYPE_SCORE_COLUMNS = [
    "against_score_sum(normal/fire/water/electric/grass/ice/fighting/poison/ground)",
    "against_score_sum(flying/psychic/bug/rock/ghost/dragon/dark/steel/fairy)",
]
STAT_COLUMNS = ["hp", "attack", "defense", "sp_attack", "sp_defense", "speed"]
BASE_NUMERIC_COLUMNS = STAT_COLUMNS + ["height_m", "weight_kg", "capture_rate", "base_egg_steps"]
DT_CATEGORICAL_COLUMNS = [
    "against_pair",
    "secondary_type",
    "secondary_against_pair",
    "abilities_0",
    "abilities_1",
    "abilities_hidden",
    "ability_against_pair",
    "evochain_0",
    "evochain_1",
    "evo_against_pair",
    "classification",
    "lookup_majority_type",
    "type_keyword_argmax",
]
LOOKUP_COLUMNS = [
    "lookup_support",
    "lookup_nunique",
    "lookup_purity",
    "lookup_majority_type",
    "lookup_is_unique",
]
LOOKUP_NUMERIC_COLUMNS = ["lookup_support", "lookup_nunique", "lookup_purity", "lookup_is_unique"]
MLP_DERIVED_COLUMNS = [
    "stat_total",
    "offense_total",
    "bulk_total",
    "physical_bias",
    "defense_bias",
    "attack_ratio",
    "defense_ratio",
    "speed_share",
    "offense_share",
    "bulk_share",
    "height_weight_ratio",
    "against_total",
    "against_gap",
    "against_ratio",
    "height_m_log1p",
    "weight_kg_log1p",
    "height_weight_ratio_log1p",
]
DT_NUMERIC_COLUMNS = BASE_NUMERIC_COLUMNS + TYPE_SCORE_COLUMNS + [
    "stat_total",
    "against_total",
    "against_gap",
] + LOOKUP_NUMERIC_COLUMNS
MLP_NUMERIC_COLUMNS = BASE_NUMERIC_COLUMNS + TYPE_SCORE_COLUMNS + MLP_DERIVED_COLUMNS + LOOKUP_NUMERIC_COLUMNS
TYPE_KEYWORDS = {
    "fire": ["fire", "flame", "burn"],
    "water": ["water", "ocean", "sea", "swim"],
    "electric": ["electric", "electricity", "thunder"],
    "grass": ["grass", "leaf", "plant", "flower"],
    "ice": ["ice", "frozen", "snow"],
    "poison": ["poison", "toxic", "venom"],
    "rock": ["rock", "stone", "fossil"],
    "ground": ["ground", "earth", "sand"],
    "psychic": ["psychic", "mind"],
    "ghost": ["ghost", "spirit"],
    "dragon": ["dragon"],
    "fighting": ["fighting", "punch", "kick"],
    "flying": ["flying", "wing"],
    "bug": ["bug", "insect"],
}
TYPE_KEYWORD_COUNT_COLUMNS = [f"kw_{type_name}_count" for type_name in TYPE_KEYWORDS]
TYPE_KEYWORD_SUMMARY_COLUMNS = [
    "type_keyword_max_count",
    "type_keyword_argmax",
    "type_keyword_total",
    "type_keyword_margin",
]
TEXT_KEYWORD_NUMERIC_COLUMNS = TYPE_KEYWORD_COUNT_COLUMNS + [
    "type_keyword_max_count",
    "type_keyword_total",
    "type_keyword_margin",
]
MINIMAL_MLP_NUMERIC_COLUMNS = (
    STAT_COLUMNS
    + ["height_m", "weight_kg"]
    + [
        "stat_total",
        "physical_bias",
        "defense_bias",
        "speed_share",
        "against_total",
        "against_gap",
    ]
    + TYPE_SCORE_COLUMNS
    + TYPE_KEYWORD_COUNT_COLUMNS
)
MINIMAL_DT_NUMERIC_COLUMNS = (
    STAT_COLUMNS
    + ["height_m", "weight_kg", "stat_total", "against_total", "against_gap"]
    + TYPE_SCORE_COLUMNS
    + TYPE_KEYWORD_COUNT_COLUMNS
)
MINIMAL_DT_CATEGORICAL_COLUMNS = [
    "secondary_type",
    "abilities_0",
    "abilities_1",
    "abilities_hidden",
    "evochain_0",
    "classification",
    "type_keyword_argmax",
]
FEATURE_SET_DESCRIPTIONS = {
    "full_engineered": {
        "dt": "interactions, lookup, keyword counts, ordinal/frequency categorical",
        "mlp": "scaled numeric + lookup + secondary one-hot + ability freq + optional TF-IDF SVD",
    },
    "minimal_user_spec": {
        "dt": "stats, height/weight, against scores, core categorical, keyword counts",
        "mlp": "stats, derived bias/share, against scores, secondary one-hot, ability freq, keyword counts",
    },
}
ENSEMBLE_WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Leakage-safe repeated CV pipeline for Kaggle Pokemon type classification."
    )
    parser.add_argument("--output-root", default="output")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-dt-candidates", type=int, default=12)
    parser.add_argument("--max-mlp-candidates", type=int, default=8)
    parser.add_argument("--max-iter", type=int, default=700)
    parser.add_argument("--tfidf-max-features", type=int, default=500)
    parser.add_argument("--svd-components", type=int, default=30)
    parser.add_argument("--disable-svd", action="store_true")
    parser.add_argument("--run-group-cv", action="store_true")
    parser.add_argument("--group-cv-top-k", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="Small smoke-test run.")
    parser.add_argument(
        "--recommended",
        action="store_true",
        help="Run one recommended DT/MLP combo with weighted soft voting for a fast final submission.",
    )
    parser.add_argument(
        "--skip-stacking",
        action="store_true",
        help="Skip OOF stacking to avoid the expensive nested CV step.",
    )
    parser.add_argument(
        "--compare-feature-sets",
        action="store_true",
        help="Compare full engineered features vs the minimal user-specified DT/MLP feature lists.",
    )
    return parser.parse_args()


def make_output_dir(output_root):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / output_root / f"final_kaggle_pipeline_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def read_data():
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    labels = sorted(train[TARGET_COLUMN].dropna().unique())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    y = train[TARGET_COLUMN].map(label_to_id).astype(int).to_numpy()
    return train, test, y, label_to_id


def extract_first_number(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan


def clean_numeric_frame(data):
    data = data.copy()
    numeric_columns = set(BASE_NUMERIC_COLUMNS + TYPE_SCORE_COLUMNS + ["percent_male", "percent_female"])
    for col in numeric_columns:
        if col in data.columns:
            data[col] = data[col].apply(extract_first_number)
    return data


def get_description_columns(data):
    return [col for col in data.columns if "description" in col]


def combine_text(data):
    text_columns = get_description_columns(data)
    parts = []
    if "classification" in data.columns:
        parts.append(data["classification"].fillna("").astype(str))
    if text_columns:
        parts.append(data[text_columns].fillna("").astype(str).agg(" ".join, axis=1))
    if not parts:
        return pd.Series([""] * len(data), index=data.index)
    return pd.concat(parts, axis=1).fillna("").astype(str).agg(" ".join, axis=1).str.lower()


def add_interactions_and_numeric(data):
    data = clean_numeric_frame(data)
    score_1, score_2 = TYPE_SCORE_COLUMNS
    for col in ["secondary_type", "abilities_0", "abilities_1", "abilities_hidden", "evochain_0", "evochain_1", "classification"]:
        if col in data.columns:
            data[col] = data[col].fillna("missing").astype(str).str.strip().replace("", "missing")
        else:
            data[col] = "missing"

    pair = data[score_1].round(4).astype(str) + "_" + data[score_2].round(4).astype(str)
    data["against_pair"] = pair
    data["secondary_against_pair"] = data["secondary_type"] + "_" + pair
    data["ability_against_pair"] = data["abilities_0"] + "_" + pair
    data["evo_against_pair"] = data["evochain_0"] + "_" + pair

    stats = data[STAT_COLUMNS].apply(pd.to_numeric, errors="coerce")
    data["stat_total"] = stats.sum(axis=1)
    data["offense_total"] = stats["attack"] + stats["sp_attack"]
    data["bulk_total"] = stats["hp"] + stats["defense"] + stats["sp_defense"]
    data["physical_bias"] = stats["attack"] - stats["sp_attack"]
    data["defense_bias"] = stats["defense"] - stats["sp_defense"]
    data["attack_ratio"] = stats["attack"] / (stats["sp_attack"] + EPS)
    data["defense_ratio"] = stats["defense"] / (stats["sp_defense"] + EPS)
    data["speed_share"] = stats["speed"] / (data["stat_total"] + EPS)
    data["offense_share"] = data["offense_total"] / (data["stat_total"] + EPS)
    data["bulk_share"] = data["bulk_total"] / (data["stat_total"] + EPS)
    data["height_weight_ratio"] = data["weight_kg"] / (data["height_m"] + EPS)
    data["against_total"] = data[score_1] + data[score_2]
    data["against_gap"] = data[score_1] - data[score_2]
    data["against_ratio"] = data[score_1] / (data[score_2] + EPS)
    for source_col, new_col in [
        ("height_m", "height_m_log1p"),
        ("weight_kg", "weight_kg_log1p"),
        ("height_weight_ratio", "height_weight_ratio_log1p"),
    ]:
        data[new_col] = np.log1p(pd.to_numeric(data[source_col], errors="coerce").clip(lower=0))

    text = combine_text(data)
    keyword_counts = []
    for type_name, keywords in TYPE_KEYWORDS.items():
        pattern = r"\b(" + "|".join(re.escape(word) for word in keywords) + r")\b"
        count = text.str.count(pattern)
        data[f"kw_{type_name}_count"] = count
        keyword_counts.append(count.to_numpy())
    keyword_matrix = np.vstack(keyword_counts).T
    data["type_keyword_max_count"] = keyword_matrix.max(axis=1)
    data["type_keyword_total"] = keyword_matrix.sum(axis=1)
    sorted_counts = np.sort(keyword_matrix, axis=1)
    data["type_keyword_margin"] = sorted_counts[:, -1] - sorted_counts[:, -2]
    keyword_names = np.array(list(TYPE_KEYWORDS.keys()))
    argmax = keyword_names[np.argmax(keyword_matrix, axis=1)]
    data["type_keyword_argmax"] = np.where(data["type_keyword_max_count"] > 0, argmax, "none")
    data["combined_text"] = text
    return data


def make_lookup_key(data):
    return (
        data["secondary_type"].fillna("missing").astype(str)
        + "_"
        + data[TYPE_SCORE_COLUMNS[0]].round(4).astype(str)
        + "_"
        + data[TYPE_SCORE_COLUMNS[1]].round(4).astype(str)
    )


class PokemonFeatureBuilder:
    def __init__(
        self,
        label_to_id,
        dt_profile="full",
        mlp_profile="full",
        use_svd=True,
        tfidf_max_features=500,
        svd_components=30,
    ):
        self.label_to_id = label_to_id
        self.id_to_label = {idx: label for label, idx in label_to_id.items()}
        self.num_classes = len(label_to_id)
        self.dt_profile = dt_profile
        self.mlp_profile = mlp_profile
        self.use_svd = use_svd and mlp_profile != "minimal"
        self.tfidf_max_features = tfidf_max_features
        self.svd_components = svd_components
        self.lookup = {}
        self.category_maps = {}
        self.frequency_maps = {}
        self.scaler = StandardScaler()
        self.secondary_encoder = None
        self.tfidf = None
        self.svd = None
        self.mlp_columns = []

    def _needs_lookup(self):
        return self.dt_profile == "full" or self.mlp_profile == "full"

    def _get_dt_numeric_columns(self):
        if self.dt_profile == "minimal":
            return [col for col in MINIMAL_DT_NUMERIC_COLUMNS]
        return [col for col in DT_NUMERIC_COLUMNS + TEXT_KEYWORD_NUMERIC_COLUMNS]

    def _get_dt_categorical_columns(self):
        if self.dt_profile == "minimal":
            return list(MINIMAL_DT_CATEGORICAL_COLUMNS)
        return list(DT_CATEGORICAL_COLUMNS)

    def _get_mlp_numeric_columns(self, data):
        if self.mlp_profile == "minimal":
            return [col for col in MINIMAL_MLP_NUMERIC_COLUMNS if col in data.columns]
        return [col for col in MLP_NUMERIC_COLUMNS + TEXT_KEYWORD_NUMERIC_COLUMNS if col in data.columns]

    def fit(self, raw_train, y):
        data = add_interactions_and_numeric(raw_train)
        if self._needs_lookup():
            self._fit_lookup(data, y)
            data = self._apply_lookup(data)
        self._fit_dt_encoders(data)
        self._fit_mlp_encoders(data)
        return self

    def transform_dt(self, raw_data):
        data = add_interactions_and_numeric(raw_data)
        if self._needs_lookup():
            data = self._apply_lookup(data)
        numeric_columns = [col for col in self._get_dt_numeric_columns() if col in data.columns]
        numeric = data[numeric_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        categorical_parts = []
        for col in self._get_dt_categorical_columns():
            series = data[col].fillna("missing").astype(str) if col in data.columns else pd.Series("missing", index=data.index)
            mapping = self.category_maps[col]
            categorical_parts.append(series.map(mapping).fillna(-1).astype(float).rename(f"ord__{col}"))
            freq_map = self.frequency_maps[col]
            categorical_parts.append(series.map(freq_map).fillna(0.0).astype(float).rename(f"freq__{col}"))
        features = pd.concat([numeric] + categorical_parts, axis=1)
        return features.astype(float).to_numpy()

    def transform_mlp(self, raw_data, extra_dt_proba=None):
        data = add_interactions_and_numeric(raw_data)
        if self._needs_lookup():
            data = self._apply_lookup(data)
        numeric = data[self.mlp_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        numeric_values = self.scaler.transform(numeric)
        blocks = [numeric_values]

        secondary = data[["secondary_type"]].fillna("missing").astype(str)
        blocks.append(self.secondary_encoder.transform(secondary))

        ability_freq = data["abilities_0"].fillna("missing").astype(str).map(self.frequency_maps["abilities_0"]).fillna(0.0)
        blocks.append(ability_freq.to_numpy().reshape(-1, 1))

        if self.tfidf is not None and self.svd is not None:
            text_values = self.tfidf.transform(data["combined_text"].fillna(""))
            blocks.append(self.svd.transform(text_values))

        if extra_dt_proba is not None:
            blocks.append(extra_dt_proba)

        return np.hstack(blocks).astype(float)

    def _fit_lookup(self, data, y):
        key = make_lookup_key(data)
        labels = pd.Series(y, index=data.index).map(self.id_to_label)
        lookup_source = pd.DataFrame({"key": key, "label": labels})
        self.lookup = {}
        for key_value, group in lookup_source.groupby("key"):
            counts = group["label"].value_counts()
            if counts.empty:
                continue
            support = int(counts.sum())
            nunique = int(counts.size)
            majority_type = counts.index[0]
            purity = float(counts.iloc[0] / support) if support else 0.0
            self.lookup[key_value] = {
                "lookup_support": support,
                "lookup_nunique": nunique,
                "lookup_purity": purity,
                "lookup_majority_type": majority_type,
                "lookup_is_unique": int(nunique == 1),
            }

    def _apply_lookup(self, data):
        data = data.copy()
        keys = make_lookup_key(data)
        defaults = {
            "lookup_support": 0,
            "lookup_nunique": 0,
            "lookup_purity": 0.0,
            "lookup_majority_type": "missing",
            "lookup_is_unique": 0,
        }
        for col in LOOKUP_COLUMNS:
            data[col] = [self.lookup.get(key, defaults)[col] for key in keys]
        return data

    def _fit_dt_encoders(self, data):
        for col in self._get_dt_categorical_columns():
            series = data[col].fillna("missing").astype(str) if col in data.columns else pd.Series("missing", index=data.index)
            values = sorted(series.unique())
            self.category_maps[col] = {value: idx for idx, value in enumerate(values)}
            self.frequency_maps[col] = series.value_counts(normalize=True).to_dict()

    def _fit_mlp_encoders(self, data):
        self.mlp_columns = self._get_mlp_numeric_columns(data)
        numeric = data[self.mlp_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        self.scaler.fit(numeric)
        try:
            self.secondary_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            self.secondary_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        self.secondary_encoder.fit(data[["secondary_type"]].fillna("missing").astype(str))
        self.frequency_maps["abilities_0"] = data["abilities_0"].fillna("missing").astype(str).value_counts(normalize=True).to_dict()
        if self.use_svd:
            self.tfidf = TfidfVectorizer(
                max_features=self.tfidf_max_features,
                min_df=2,
                max_df=1.0,
                ngram_range=(1, 1),
                stop_words="english",
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
            )
            text_values = self.tfidf.fit_transform(data["combined_text"].fillna(""))
            n_components = min(self.svd_components, max(1, text_values.shape[1] - 1), max(1, text_values.shape[0] - 1))
            self.svd = TruncatedSVD(n_components=n_components, random_state=SEED)
            self.svd.fit(text_values)


def align_proba(prob, classes, num_classes):
    aligned = np.zeros((prob.shape[0], num_classes), dtype=float)
    for source_idx, class_idx in enumerate(classes):
        aligned[:, int(class_idx)] = prob[:, source_idx]
    return aligned


def get_dt_grid(seed):
    grid = []
    for max_depth, min_samples_split, min_samples_leaf, class_weight, criterion in product(
        [5, 7, 9, 12, None],
        [2, 5, 10, 20],
        [1, 3, 5, 8, 12],
        [None, "balanced"],
        ["gini", "entropy", "log_loss"],
    ):
        grid.append(
            {
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
                "class_weight": class_weight,
                "criterion": criterion,
                "random_state": seed,
            }
        )
    priority = [
        {"max_depth": 7, "min_samples_split": 5, "min_samples_leaf": 3, "class_weight": "balanced", "criterion": "entropy", "random_state": seed},
        {"max_depth": 9, "min_samples_split": 5, "min_samples_leaf": 3, "class_weight": "balanced", "criterion": "entropy", "random_state": seed},
        {"max_depth": 7, "min_samples_split": 5, "min_samples_leaf": 5, "class_weight": "balanced", "criterion": "gini", "random_state": seed},
        {"max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 1, "class_weight": "balanced", "criterion": "entropy", "random_state": seed},
    ]
    seen = set()
    ordered = []
    for config in priority + grid:
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            ordered.append(config)
            seen.add(key)
    return ordered


def get_mlp_grid(seed, max_iter):
    grid = []
    for hidden_layer_sizes, activation, alpha, lr, batch_size, random_state in product(
        [(64,), (128,), (64, 32), (128, 64)],
        ["relu", "tanh"],
        [1e-5, 1e-4, 1e-3, 1e-2],
        [1e-4, 5e-4, 1e-3],
        ["auto", 16, 32],
        [seed, seed + 1],
    ):
        grid.append(
            {
                "hidden_layer_sizes": hidden_layer_sizes,
                "activation": activation,
                "alpha": alpha,
                "learning_rate_init": lr,
                "batch_size": batch_size,
                "max_iter": max_iter,
                "early_stopping": True,
                "validation_fraction": 0.1,
                "n_iter_no_change": 30,
                "random_state": random_state,
                "solver": "adam",
            }
        )
    priority = [
        {"hidden_layer_sizes": (64, 32), "activation": "relu", "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 32, "max_iter": max_iter, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 30, "random_state": seed, "solver": "adam"},
        {"hidden_layer_sizes": (128, 64), "activation": "relu", "alpha": 1e-3, "learning_rate_init": 5e-4, "batch_size": 32, "max_iter": max_iter, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 30, "random_state": seed, "solver": "adam"},
        {"hidden_layer_sizes": (64,), "activation": "tanh", "alpha": 1e-3, "learning_rate_init": 5e-4, "batch_size": 16, "max_iter": max_iter, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 30, "random_state": seed, "solver": "adam"},
    ]
    seen = set()
    ordered = []
    for config in priority + grid:
        key = json.dumps(config, sort_keys=True, default=str)
        if key not in seen:
            ordered.append(config)
            seen.add(key)
    return ordered


def get_recommended_configs(seed, max_iter):
    dt_config = {
        "max_depth": 7,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "class_weight": "balanced",
        "criterion": "entropy",
        "random_state": seed,
    }
    mlp_config = {
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "batch_size": 32,
        "max_iter": max_iter,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
        "random_state": seed,
        "solver": "adam",
    }
    return dt_config, mlp_config


def apply_recommended_settings(args):
    args.max_dt_candidates = 1
    args.max_mlp_candidates = 1
    args.n_splits = 5
    args.n_repeats = 5 if args.compare_feature_sets else 1
    args.max_iter = min(args.max_iter, 500)
    args.skip_stacking = True
    args.run_group_cv = False


def get_candidate_pairs(args):
    if args.recommended:
        dt_config, mlp_config = get_recommended_configs(args.seed, args.max_iter)
        return [(dt_config, mlp_config)]
    dt_grid = get_dt_grid(args.seed)[: args.max_dt_candidates]
    mlp_grid = get_mlp_grid(args.seed, args.max_iter)[: args.max_mlp_candidates]
    return [(dt_config, mlp_config) for dt_config, mlp_config in product(dt_grid, mlp_grid)]


def get_feature_set_plans(args):
    if args.compare_feature_sets:
        return [
            {
                "feature_set": "full_engineered",
                "dt_profile": "full",
                "mlp_profile": "full",
                "suffix": "full",
            },
            {
                "feature_set": "minimal_user_spec",
                "dt_profile": "minimal",
                "mlp_profile": "minimal",
                "suffix": "minimal",
            },
        ]
    return [
        {
            "feature_set": "full_engineered",
            "dt_profile": "full",
            "mlp_profile": "full",
            "suffix": "full",
        }
    ]


def build_profile_kwargs(base_kwargs, plan):
    return {
        **base_kwargs,
        "dt_profile": plan["dt_profile"],
        "mlp_profile": plan["mlp_profile"],
    }


def get_ensemble_weights(args):
    if args.recommended:
        return [0.6, 0.7, 0.8]
    return ENSEMBLE_WEIGHTS


def predict_confidence_aware(dt_prob, mlp_prob):
    sorted_dt = np.sort(dt_prob, axis=1)
    margin = sorted_dt[:, -1] - sorted_dt[:, -2]
    dt_weight = np.where(margin >= 0.5, 0.85, np.where(margin >= 0.25, 0.7, 0.55))
    return np.argmax(dt_weight[:, None] * dt_prob + (1 - dt_weight)[:, None] * mlp_prob, axis=1)


def evaluate_probabilities(
    y_true,
    dt_prob,
    mlp_prob,
    candidate_id,
    dt_config,
    mlp_config,
    fold_id,
    class_labels,
    feature_set,
    dt_profile,
    mlp_profile,
    ensemble_weights=None,
    include_extra_methods=True,
):
    rows = []
    pred_dt = np.argmax(dt_prob, axis=1)
    pred_mlp = np.argmax(mlp_prob, axis=1)
    weights = ensemble_weights or ENSEMBLE_WEIGHTS
    method_preds = {
        "dt_only": pred_dt,
        "mlp_only": pred_mlp,
    }
    if include_extra_methods:
        method_preds.update(
            {
                "soft_voting": np.argmax(0.5 * dt_prob + 0.5 * mlp_prob, axis=1),
                "hard_voting": np.where(
                    pred_dt == pred_mlp,
                    pred_dt,
                    np.argmax(0.5 * dt_prob + 0.5 * mlp_prob, axis=1),
                ),
                "confidence_aware": predict_confidence_aware(dt_prob, mlp_prob),
            }
        )
    for weight in weights:
        method_preds[f"weighted_soft_{weight:.1f}"] = np.argmax(weight * dt_prob + (1 - weight) * mlp_prob, axis=1)

    for method, pred in method_preds.items():
        class_f1 = f1_score(y_true, pred, average=None, labels=np.arange(len(class_labels)), zero_division=0)
        row = {
            "experiment_id": f"{candidate_id}__{method}",
            "candidate_id": candidate_id,
            "fold_id": fold_id,
            "ensemble_method": method,
            "ensemble_weight": method.replace("weighted_soft_", "") if method.startswith("weighted_soft_") else "",
            "fold_macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            "dt_config": json.dumps(dt_config, sort_keys=True, default=str),
            "mlp_config": json.dumps(mlp_config, sort_keys=True, default=str),
            "feature_set": feature_set,
            "dt_profile": dt_profile,
            "mlp_profile": mlp_profile,
        }
        for label, value in zip(class_labels, class_f1):
            row[f"class_f1_{label}"] = value
        rows.append(row)
    return rows


def make_inner_oof_dt_proba(raw_train, y_train, builder_kwargs, dt_config, num_classes, seed):
    oof = np.zeros((len(raw_train), num_classes), dtype=float)
    _, counts = np.unique(y_train, return_counts=True)
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        builder = PokemonFeatureBuilder(**builder_kwargs).fit(raw_train, y_train)
        model = DecisionTreeClassifier(**dt_config)
        model.fit(builder.transform_dt(raw_train), y_train)
        return align_proba(model.predict_proba(builder.transform_dt(raw_train)), model.classes_, num_classes)
    inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for inner_train_idx, inner_valid_idx in inner_cv.split(raw_train, y_train):
        builder = PokemonFeatureBuilder(**builder_kwargs).fit(raw_train.iloc[inner_train_idx], y_train[inner_train_idx])
        x_train = builder.transform_dt(raw_train.iloc[inner_train_idx])
        x_valid = builder.transform_dt(raw_train.iloc[inner_valid_idx])
        model = DecisionTreeClassifier(**dt_config)
        model.fit(x_train, y_train[inner_train_idx])
        oof[inner_valid_idx] = align_proba(model.predict_proba(x_valid), model.classes_, num_classes)
    return oof


def run_fold(
    raw_train,
    y,
    train_idx,
    valid_idx,
    candidate_id,
    dt_config,
    mlp_config,
    builder_kwargs,
    class_labels,
    seed,
    feature_set,
    dt_profile,
    mlp_profile,
    skip_stacking=False,
    ensemble_weights=None,
    include_extra_methods=True,
):
    fold_train = raw_train.iloc[train_idx].reset_index(drop=True)
    fold_valid = raw_train.iloc[valid_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_valid = y[valid_idx]
    builder = PokemonFeatureBuilder(**builder_kwargs).fit(fold_train, y_train)

    x_dt_train = builder.transform_dt(fold_train)
    x_dt_valid = builder.transform_dt(fold_valid)
    dt_model = DecisionTreeClassifier(**dt_config)
    dt_model.fit(x_dt_train, y_train)
    dt_valid_prob = align_proba(dt_model.predict_proba(x_dt_valid), dt_model.classes_, builder.num_classes)

    x_mlp_train = builder.transform_mlp(fold_train)
    x_mlp_valid = builder.transform_mlp(fold_valid)
    mlp_model = MLPClassifier(**mlp_config)
    mlp_model.fit(x_mlp_train, y_train)
    mlp_valid_prob = align_proba(mlp_model.predict_proba(x_mlp_valid), mlp_model.classes_, builder.num_classes)

    rows = evaluate_probabilities(
        y_valid,
        dt_valid_prob,
        mlp_valid_prob,
        candidate_id,
        dt_config,
        mlp_config,
        fold_id="repeated_stratified",
        class_labels=class_labels,
        feature_set=feature_set,
        dt_profile=dt_profile,
        mlp_profile=mlp_profile,
        ensemble_weights=ensemble_weights,
        include_extra_methods=include_extra_methods,
    )

    if not skip_stacking:
        oof_dt_train_prob = make_inner_oof_dt_proba(
            fold_train,
            y_train,
            builder_kwargs,
            dt_config,
            builder.num_classes,
            seed,
        )
        x_stack_train = builder.transform_mlp(fold_train, extra_dt_proba=oof_dt_train_prob)
        x_stack_valid = builder.transform_mlp(fold_valid, extra_dt_proba=dt_valid_prob)
        stack_model = MLPClassifier(**mlp_config)
        stack_model.fit(x_stack_train, y_train)
        stack_prob = align_proba(stack_model.predict_proba(x_stack_valid), stack_model.classes_, builder.num_classes)
        stack_pred = np.argmax(stack_prob, axis=1)
        stack_class_f1 = f1_score(y_valid, stack_pred, average=None, labels=np.arange(len(class_labels)), zero_division=0)
        stack_row = {
            "experiment_id": f"{candidate_id}__oof_stacking",
            "candidate_id": candidate_id,
            "fold_id": "repeated_stratified",
            "ensemble_method": "oof_stacking",
            "ensemble_weight": "",
            "fold_macro_f1": f1_score(y_valid, stack_pred, average="macro", zero_division=0),
            "dt_config": json.dumps(dt_config, sort_keys=True, default=str),
            "mlp_config": json.dumps(mlp_config, sort_keys=True, default=str),
            "feature_set": feature_set,
            "dt_profile": dt_profile,
            "mlp_profile": mlp_profile,
        }
        for label, value in zip(class_labels, stack_class_f1):
            stack_row[f"class_f1_{label}"] = value
        rows.append(stack_row)
    return rows


def summarize_results(fold_rows):
    results = pd.DataFrame(fold_rows)
    class_columns = [col for col in results.columns if col.startswith("class_f1_")]
    grouped = results.groupby(
        [
            "experiment_id",
            "candidate_id",
            "ensemble_method",
            "ensemble_weight",
            "feature_set",
            "dt_profile",
            "mlp_profile",
            "dt_config",
            "mlp_config",
        ],
        dropna=False,
    )
    summary = grouped.agg(
        mean_macro_f1=("fold_macro_f1", "mean"),
        std_macro_f1=("fold_macro_f1", "std"),
        min_macro_f1=("fold_macro_f1", "min"),
        max_macro_f1=("fold_macro_f1", "max"),
        fold_f1_values=("fold_macro_f1", lambda values: json.dumps([round(float(v), 6) for v in values])),
    ).reset_index()
    summary["std_macro_f1"] = summary["std_macro_f1"].fillna(0.0)
    summary["stability_score"] = summary["mean_macro_f1"] - 0.5 * summary["std_macro_f1"]
    class_summary = grouped[class_columns].mean().reset_index()
    summary = summary.merge(
        class_summary,
        on=[
            "experiment_id",
            "candidate_id",
            "ensemble_method",
            "ensemble_weight",
            "feature_set",
            "dt_profile",
            "mlp_profile",
            "dt_config",
            "mlp_config",
        ],
    )
    return summary.sort_values(["stability_score", "mean_macro_f1"], ascending=False).reset_index(drop=True)


def run_repeated_cv(raw_train, y, args, builder_kwargs, class_labels):
    candidate_pairs = get_candidate_pairs(args)
    feature_plans = get_feature_set_plans(args)
    cv = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)
    rows = []
    total = len(candidate_pairs) * len(feature_plans) * args.n_splits * args.n_repeats
    with tqdm(total=total, desc="Repeated stratified CV") as progress:
        for plan in feature_plans:
            profile_kwargs = build_profile_kwargs(builder_kwargs, plan)
            for candidate_idx, (dt_config, mlp_config) in enumerate(candidate_pairs, start=1):
                candidate_id = f"candidate_{candidate_idx:03d}_{plan['suffix']}"
                for fold_number, (train_idx, valid_idx) in enumerate(cv.split(raw_train, y), start=1):
                    fold_rows = run_fold(
                        raw_train,
                        y,
                        train_idx,
                        valid_idx,
                        candidate_id,
                        dt_config,
                        mlp_config,
                        profile_kwargs,
                        class_labels,
                        args.seed + fold_number,
                        feature_set=plan["feature_set"],
                        dt_profile=plan["dt_profile"],
                        mlp_profile=plan["mlp_profile"],
                        skip_stacking=args.skip_stacking,
                        ensemble_weights=get_ensemble_weights(args),
                        include_extra_methods=not args.recommended,
                    )
                    for row in fold_rows:
                        row["fold_number"] = fold_number
                        row["seed"] = args.seed
                    rows.extend(fold_rows)
                    progress.update(1)
    return rows


def run_group_cv_for_top(raw_train, y, summary, args, builder_kwargs, class_labels):
    if not args.run_group_cv:
        summary["group_cv_mean_macro_f1"] = np.nan
        summary["group_cv_drop"] = np.nan
        return summary
    groups = raw_train["evochain_0"].fillna(raw_train["id"].astype(str)).astype(str).to_numpy()
    group_cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    group_scores = defaultdict(list)
    top_rows = summary.head(args.group_cv_top_k)
    config_lookup = {}
    for _, row in top_rows.iterrows():
        config_lookup[row["candidate_id"]] = {
            "dt_config": json.loads(row["dt_config"]),
            "mlp_config": json.loads(row["mlp_config"]),
            "feature_set": row.get("feature_set", "full_engineered"),
            "dt_profile": row.get("dt_profile", "full"),
            "mlp_profile": row.get("mlp_profile", "full"),
        }
    for candidate_id, config in tqdm(config_lookup.items(), desc="Group CV diagnostics"):
        profile_kwargs = build_profile_kwargs(
            builder_kwargs,
            {
                "dt_profile": config["dt_profile"],
                "mlp_profile": config["mlp_profile"],
            },
        )
        for train_idx, valid_idx in group_cv.split(raw_train, y, groups):
            fold_rows = run_fold(
                raw_train,
                y,
                train_idx,
                valid_idx,
                candidate_id,
                config["dt_config"],
                config["mlp_config"],
                profile_kwargs,
                class_labels,
                args.seed,
                feature_set=config["feature_set"],
                dt_profile=config["dt_profile"],
                mlp_profile=config["mlp_profile"],
                skip_stacking=args.skip_stacking,
                ensemble_weights=get_ensemble_weights(args),
                include_extra_methods=not args.recommended,
            )
            for row in fold_rows:
                if row["experiment_id"] in set(top_rows["experiment_id"]):
                    group_scores[row["experiment_id"]].append(row["fold_macro_f1"])
    summary["group_cv_mean_macro_f1"] = summary["experiment_id"].map(
        lambda exp_id: float(np.mean(group_scores[exp_id])) if group_scores.get(exp_id) else np.nan
    )
    summary["group_cv_drop"] = summary["mean_macro_f1"] - summary["group_cv_mean_macro_f1"]
    return summary


def build_feature_set_comparison(summary):
    if "feature_set" not in summary.columns or summary["feature_set"].nunique() < 2:
        return None
    comparison_rows = []
    group_cols = ["ensemble_method", "ensemble_weight", "dt_config", "mlp_config"]
    for keys, group in summary.groupby(group_cols, dropna=False):
        if isinstance(keys, tuple):
            method, weight, dt_config, mlp_config = keys
        else:
            method, weight, dt_config, mlp_config = keys, "", "", ""
        by_feature_set = group.set_index("feature_set")
        for feature_set in ["full_engineered", "minimal_user_spec"]:
            if feature_set not in by_feature_set.index:
                continue
            row = by_feature_set.loc[feature_set]
            comparison_rows.append(
                {
                    "ensemble_method": method,
                    "ensemble_weight": weight,
                    "feature_set": feature_set,
                    "dt_profile": row["dt_profile"],
                    "mlp_profile": row["mlp_profile"],
                    "mean_macro_f1": row["mean_macro_f1"],
                    "std_macro_f1": row["std_macro_f1"],
                    "stability_score": row["stability_score"],
                    "experiment_id": row["experiment_id"],
                }
            )
        if {"full_engineered", "minimal_user_spec"}.issubset(by_feature_set.index):
            full_score = float(by_feature_set.loc["full_engineered", "mean_macro_f1"])
            minimal_score = float(by_feature_set.loc["minimal_user_spec", "mean_macro_f1"])
            comparison_rows.append(
                {
                    "ensemble_method": method,
                    "ensemble_weight": weight,
                    "feature_set": "delta_full_minus_minimal",
                    "dt_profile": "",
                    "mlp_profile": "",
                    "mean_macro_f1": full_score - minimal_score,
                    "std_macro_f1": np.nan,
                    "stability_score": np.nan,
                    "experiment_id": "",
                }
            )
    if not comparison_rows:
        return None
    return pd.DataFrame(comparison_rows).sort_values(
        ["ensemble_method", "ensemble_weight", "feature_set"],
        ascending=[True, True, True],
    )


def select_best_experiment(summary, confidence_margin=0.005):
    preferred_methods = {"dt_only", "mlp_only", "oof_stacking"}
    preferred_mask = summary["ensemble_method"].isin(preferred_methods) | summary["ensemble_method"].str.startswith("weighted_soft_")
    preferred = summary[preferred_mask].copy()
    if preferred.empty:
        preferred = summary.copy()
    preferred_best = preferred.sort_values(["stability_score", "mean_macro_f1"], ascending=False).iloc[0]

    confidence_rows = summary[summary["ensemble_method"].eq("confidence_aware")]
    if not confidence_rows.empty:
        confidence_best = confidence_rows.sort_values(["stability_score", "mean_macro_f1"], ascending=False).iloc[0]
        if confidence_best["stability_score"] >= preferred_best["stability_score"] + confidence_margin:
            return confidence_best.to_dict()

    return preferred_best.to_dict()


def train_final_and_predict(raw_train, raw_test, y, best_row, builder_kwargs, label_to_id):
    dt_config = json.loads(best_row["dt_config"])
    mlp_config = json.loads(best_row["mlp_config"])
    profile_kwargs = {
        **builder_kwargs,
        "dt_profile": best_row.get("dt_profile", "full"),
        "mlp_profile": best_row.get("mlp_profile", "full"),
    }
    builder = PokemonFeatureBuilder(**profile_kwargs).fit(raw_train, y)
    x_dt_train = builder.transform_dt(raw_train)
    x_dt_test = builder.transform_dt(raw_test)
    dt_model = DecisionTreeClassifier(**dt_config)
    dt_model.fit(x_dt_train, y)
    dt_test_prob = align_proba(dt_model.predict_proba(x_dt_test), dt_model.classes_, builder.num_classes)

    method = best_row["ensemble_method"]
    if method == "dt_only":
        pred = np.argmax(dt_test_prob, axis=1)
    else:
        if method == "oof_stacking":
            oof_dt_train_prob = make_inner_oof_dt_proba(
                raw_train.reset_index(drop=True),
                y,
                profile_kwargs,
                dt_config,
                builder.num_classes,
                SEED,
            )
            x_mlp_train = builder.transform_mlp(raw_train, extra_dt_proba=oof_dt_train_prob)
            x_mlp_test = builder.transform_mlp(raw_test, extra_dt_proba=dt_test_prob)
        else:
            x_mlp_train = builder.transform_mlp(raw_train)
            x_mlp_test = builder.transform_mlp(raw_test)
        mlp_model = MLPClassifier(**mlp_config)
        mlp_model.fit(x_mlp_train, y)
        mlp_test_prob = align_proba(mlp_model.predict_proba(x_mlp_test), mlp_model.classes_, builder.num_classes)
        if method == "mlp_only" or method == "oof_stacking":
            pred = np.argmax(mlp_test_prob, axis=1)
        elif method == "hard_voting":
            dt_pred = np.argmax(dt_test_prob, axis=1)
            mlp_pred = np.argmax(mlp_test_prob, axis=1)
            pred = np.where(dt_pred == mlp_pred, dt_pred, np.argmax(0.5 * dt_test_prob + 0.5 * mlp_test_prob, axis=1))
        elif method == "soft_voting":
            pred = np.argmax(0.5 * dt_test_prob + 0.5 * mlp_test_prob, axis=1)
        elif method == "confidence_aware":
            pred = predict_confidence_aware(dt_test_prob, mlp_test_prob)
        else:
            weight = float(best_row["ensemble_weight"])
            pred = np.argmax(weight * dt_test_prob + (1 - weight) * mlp_test_prob, axis=1)
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return [id_to_label[int(label)] for label in pred]


def write_outputs(output_dir, raw_test, pred_labels, summary, fold_rows, best_row, args, builder_kwargs, feature_comparison=None):
    results_path = output_dir / "experiment_results.csv"
    summary.to_csv(results_path, index=False)
    fold_rows_path = output_dir / "experiment_fold_results.csv"
    pd.DataFrame(fold_rows).to_csv(fold_rows_path, index=False)
    comparison_path = None
    if feature_comparison is not None and not feature_comparison.empty:
        comparison_path = output_dir / "feature_set_comparison.csv"
        feature_comparison.to_csv(comparison_path, index=False)
    submission_path = output_dir / "submission.csv"
    pd.DataFrame({"id": raw_test["id"], TARGET_COLUMN: pred_labels}).to_csv(submission_path, index=False)
    save_kaggle_score_template(output_dir, ["submission.csv"])
    def none_if_nan(value):
        if pd.isna(value):
            return None
        return value

    feature_set_name = best_row.get("feature_set", "full_engineered")
    run_config = {
        "selected_experiment_row_id": best_row["experiment_id"],
        "feature_set": feature_set_name,
        "dt_profile": best_row.get("dt_profile", "full"),
        "mlp_profile": best_row.get("mlp_profile", "full"),
        "feature_configuration": {
            "selected": FEATURE_SET_DESCRIPTIONS.get(feature_set_name, {}),
            "full_engineered": FEATURE_SET_DESCRIPTIONS["full_engineered"],
            "minimal_user_spec": FEATURE_SET_DESCRIPTIONS["minimal_user_spec"],
            "builder_kwargs": builder_kwargs,
        },
        "preprocessing_settings": vars(args),
        "dt_hyperparameters": json.loads(best_row["dt_config"]),
        "mlp_hyperparameters": json.loads(best_row["mlp_config"]),
        "ensemble_method": best_row["ensemble_method"],
        "ensemble_weight": best_row["ensemble_weight"],
        "cv_performance": {
            "mean_macro_f1": best_row["mean_macro_f1"],
            "std_macro_f1": best_row["std_macro_f1"],
            "min_macro_f1": best_row["min_macro_f1"],
            "max_macro_f1": best_row["max_macro_f1"],
            "stability_score": best_row["stability_score"],
            "fold_f1_values": best_row["fold_f1_values"],
            "group_cv_mean_macro_f1": none_if_nan(best_row.get("group_cv_mean_macro_f1", np.nan)),
            "group_cv_drop": none_if_nan(best_row.get("group_cv_drop", np.nan)),
        },
        "random_seed": args.seed,
        "results_file": str(results_path.relative_to(PROJECT_ROOT)),
        "fold_results_file": str(fold_rows_path.relative_to(PROJECT_ROOT)),
        "submission_file": str(submission_path.relative_to(PROJECT_ROOT)),
    }
    if comparison_path is not None:
        run_config["feature_set_comparison_file"] = str(comparison_path.relative_to(PROJECT_ROOT))
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False, default=str)
    return results_path, submission_path, comparison_path


def print_feature_set_comparison(feature_comparison):
    if feature_comparison is None or feature_comparison.empty:
        return
    print("\nFeature set comparison (same hyperparameters, same CV folds):")
    for (method, weight), group in feature_comparison.groupby(["ensemble_method", "ensemble_weight"], dropna=False):
        label = method if not weight else f"{method} (weight={weight})"
        rows = group.set_index("feature_set")
        if "full_engineered" in rows.index and "minimal_user_spec" in rows.index:
            full_score = rows.loc["full_engineered", "mean_macro_f1"]
            minimal_score = rows.loc["minimal_user_spec", "mean_macro_f1"]
            delta = full_score - minimal_score
            winner = "full" if delta >= 0 else "minimal"
            print(
                f"  {label}: full={full_score:.4f}  minimal={minimal_score:.4f}  "
                f"delta={delta:+.4f} ({winner} wins)"
            )


def main():
    args = parse_args()
    if args.recommended:
        apply_recommended_settings(args)
    if args.quick:
        args.n_splits = 2
        args.n_repeats = 1
        args.max_dt_candidates = 2
        args.max_mlp_candidates = 2
        args.max_iter = min(args.max_iter, 80)
        args.disable_svd = True
        args.skip_stacking = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    output_dir = make_output_dir(args.output_root)
    raw_train, raw_test, y, label_to_id = read_data()
    class_labels = [label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    builder_kwargs = {
        "label_to_id": label_to_id,
        "use_svd": not args.disable_svd,
        "tfidf_max_features": args.tfidf_max_features,
        "svd_components": args.svd_components,
    }
    fold_rows = run_repeated_cv(raw_train, y, args, builder_kwargs, class_labels)
    summary = summarize_results(fold_rows)
    feature_comparison = build_feature_set_comparison(summary) if args.compare_feature_sets else None
    summary = run_group_cv_for_top(raw_train, y, summary, args, builder_kwargs, class_labels)
    summary = summary.sort_values(["stability_score", "mean_macro_f1"], ascending=False).reset_index(drop=True)
    best_row = select_best_experiment(summary)
    pred_labels = train_final_and_predict(raw_train, raw_test, y, best_row, builder_kwargs, label_to_id)
    results_path, submission_path, comparison_path = write_outputs(
        output_dir,
        raw_test,
        pred_labels,
        summary,
        fold_rows,
        best_row,
        args,
        builder_kwargs,
        feature_comparison=feature_comparison,
    )
    print(f"Experiment results saved to: {results_path}")
    print(f"Final single submission saved to: {submission_path}")
    if comparison_path is not None:
        print(f"Feature set comparison saved to: {comparison_path}")
        print_feature_set_comparison(feature_comparison)
    print(
        "Best experiment: "
        f"{best_row['experiment_id']} feature_set={best_row.get('feature_set', 'full_engineered')} "
        f"method={best_row['ensemble_method']} "
        f"mean_macro_f1={best_row['mean_macro_f1']:.4f} "
        f"std={best_row['std_macro_f1']:.4f} "
        f"stability={best_row['stability_score']:.4f}"
    )


if __name__ == "__main__":
    main()
