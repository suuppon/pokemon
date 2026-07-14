import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
EPS = 1e-6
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


def add_interactions_and_numeric(data, include_evo=True, include_classification=True):
    data = clean_numeric_frame(data)
    score_1, score_2 = TYPE_SCORE_COLUMNS
    for col in [
        "secondary_type",
        "abilities_0",
        "abilities_1",
        "abilities_hidden",
        "evochain_0",
        "evochain_1",
        "classification",
    ]:
        if col in data.columns:
            data[col] = data[col].fillna("missing").astype(str).str.strip().replace("", "missing")
        else:
            data[col] = "missing"

    pair = data[score_1].round(4).astype(str) + "_" + data[score_2].round(4).astype(str)
    data["against_pair"] = pair
    data["secondary_against_pair"] = data["secondary_type"] + "_" + pair
    data["ability_against_pair"] = data["abilities_0"] + "_" + pair
    if include_evo:
        data["evo_against_pair"] = data["evochain_0"] + "_" + pair

    if not include_classification:
        data["classification"] = "missing"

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
        lookup_mode="fold_safe",
        feature_ablation="full",
    ):
        self.label_to_id = label_to_id
        self.id_to_label = {idx: label for label, idx in label_to_id.items()}
        self.num_classes = len(label_to_id)
        self.dt_profile = dt_profile
        self.mlp_profile = mlp_profile
        self.use_svd = use_svd and mlp_profile != "minimal"
        self.tfidf_max_features = tfidf_max_features
        self.svd_components = svd_components
        self.lookup_mode = lookup_mode
        self.feature_ablation = feature_ablation
        self.lookup = {}
        self.category_maps = {}
        self.frequency_maps = {}
        self.scaler = StandardScaler()
        self.secondary_encoder = None
        self.tfidf = None
        self.svd = None
        self.mlp_columns = []

    def _include_evo(self):
        return self.feature_ablation not in {"no_evochain", "no_evochain_classification"}

    def _include_classification(self):
        return self.feature_ablation not in {"no_classification", "no_evochain_classification"}

    def _needs_lookup(self):
        if self.lookup_mode == "none" or self.feature_ablation == "no_lookup":
            return False
        return self.dt_profile == "full" or self.mlp_profile == "full"

    def _prepare_data(self, raw_data):
        return add_interactions_and_numeric(
            raw_data,
            include_evo=self._include_evo(),
            include_classification=self._include_classification(),
        )

    def _get_dt_numeric_columns(self):
        if self.dt_profile == "minimal":
            return [col for col in MINIMAL_DT_NUMERIC_COLUMNS]
        columns = [col for col in DT_NUMERIC_COLUMNS + TEXT_KEYWORD_NUMERIC_COLUMNS]
        if not self._needs_lookup():
            columns = [col for col in columns if col not in LOOKUP_NUMERIC_COLUMNS]
        return columns

    def _get_dt_categorical_columns(self):
        if self.dt_profile == "minimal":
            columns = list(MINIMAL_DT_CATEGORICAL_COLUMNS)
        else:
            columns = list(DT_CATEGORICAL_COLUMNS)
        if not self._include_evo():
            columns = [col for col in columns if col not in {"evochain_0", "evochain_1", "evo_against_pair"}]
        if not self._include_classification():
            columns = [col for col in columns if col != "classification"]
        if not self._needs_lookup():
            columns = [col for col in columns if col != "lookup_majority_type"]
        return columns

    def _get_mlp_numeric_columns(self, data):
        if self.mlp_profile == "minimal":
            return [col for col in MINIMAL_MLP_NUMERIC_COLUMNS if col in data.columns]
        columns = [col for col in MLP_NUMERIC_COLUMNS + TEXT_KEYWORD_NUMERIC_COLUMNS if col in data.columns]
        if not self._needs_lookup():
            columns = [col for col in columns if col not in LOOKUP_NUMERIC_COLUMNS]
        return columns

    def fit(self, raw_train, y):
        data = self._prepare_data(raw_train)
        if self._needs_lookup():
            self._fit_lookup(data, y)
            if self.lookup_mode == "loo":
                data = self._apply_lookup_loo(data, y)
            else:
                data = self._apply_lookup(data)
        self._fit_dt_encoders(data)
        self._fit_mlp_encoders(data)
        return self

    def transform_dt(self, raw_data, y=None, is_train=False):
        data = self._prepare_data(raw_data)
        if self._needs_lookup():
            if self.lookup_mode == "loo" and is_train and y is not None:
                data = self._apply_lookup_loo(data, y)
            else:
                data = self._apply_lookup(data)
        numeric_columns = [col for col in self._get_dt_numeric_columns() if col in data.columns]
        numeric = data[numeric_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        categorical_parts = []
        for col in self._get_dt_categorical_columns():
            series = (
                data[col].fillna("missing").astype(str)
                if col in data.columns
                else pd.Series("missing", index=data.index)
            )
            mapping = self.category_maps[col]
            categorical_parts.append(series.map(mapping).fillna(-1).astype(float).rename(f"ord__{col}"))
            freq_map = self.frequency_maps[col]
            categorical_parts.append(series.map(freq_map).fillna(0.0).astype(float).rename(f"freq__{col}"))
        features = pd.concat([numeric] + categorical_parts, axis=1)
        return features.astype(float).to_numpy()

    def transform_mlp(self, raw_data, extra_dt_proba=None, y=None, is_train=False):
        data = self._prepare_data(raw_data)
        if self._needs_lookup():
            if self.lookup_mode == "loo" and is_train and y is not None:
                data = self._apply_lookup_loo(data, y)
            else:
                data = self._apply_lookup(data)
        numeric = data[self.mlp_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        numeric_values = self.scaler.transform(numeric)
        blocks = [numeric_values]

        secondary = data[["secondary_type"]].fillna("missing").astype(str)
        blocks.append(self.secondary_encoder.transform(secondary))

        ability_freq = (
            data["abilities_0"]
            .fillna("missing")
            .astype(str)
            .map(self.frequency_maps["abilities_0"])
            .fillna(0.0)
        )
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

    def _apply_lookup_loo(self, data, y):
        data = data.copy()
        keys = make_lookup_key(data)
        labels = pd.Series(y, index=data.index).map(self.id_to_label)
        defaults = {
            "lookup_support": 0,
            "lookup_nunique": 0,
            "lookup_purity": 0.0,
            "lookup_majority_type": "missing",
            "lookup_is_unique": 0,
        }
        lookup_values = {col: [] for col in LOOKUP_COLUMNS}
        for idx in data.index:
            key = keys.loc[idx]
            peer_labels = labels[(keys == key) & (labels.index != idx)]
            if peer_labels.empty:
                stats = defaults
            else:
                counts = peer_labels.value_counts()
                support = int(counts.sum())
                nunique = int(counts.size)
                majority_type = counts.index[0]
                purity = float(counts.iloc[0] / support) if support else 0.0
                stats = {
                    "lookup_support": support,
                    "lookup_nunique": nunique,
                    "lookup_purity": purity,
                    "lookup_majority_type": majority_type,
                    "lookup_is_unique": int(nunique == 1),
                }
            for col in LOOKUP_COLUMNS:
                lookup_values[col].append(stats[col])
        for col in LOOKUP_COLUMNS:
            data[col] = lookup_values[col]
        return data

    def _fit_dt_encoders(self, data):
        for col in self._get_dt_categorical_columns():
            series = (
                data[col].fillna("missing").astype(str)
                if col in data.columns
                else pd.Series("missing", index=data.index)
            )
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
        self.frequency_maps["abilities_0"] = (
            data["abilities_0"].fillna("missing").astype(str).value_counts(normalize=True).to_dict()
        )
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
            n_components = min(
                self.svd_components,
                max(1, text_values.shape[1] - 1),
                max(1, text_values.shape[0] - 1),
            )
            self.svd = TruncatedSVD(n_components=n_components, random_state=SEED)
            self.svd.fit(text_values)
