from collections import Counter
import re

import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from utils.pokemon_feature_builder import PokemonFeatureBuilder

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
DESCRIPTION_STOP_WORDS = stop_words | {
    "pokemon",
    "pokémon",
    "pokmon",
    "this",
    "that",
    "these",
    "those",
    "will",
    "can",
    "may",
    "one",
    "two",
    "also",
    "said",
    "known",
    "called",
    "body",
    "using",
    "used",
    "uses",
    "make",
    "makes",
    "made",
    "many",
    "much",
    "often",
    "sometimes",
    "usually",
    "appears",
    "appear",
    "people",
    "trainer",
    "trainers",
}

STAT_COLUMNS = ["hp", "attack", "defense", "sp_attack", "sp_defense", "speed"]
PROFILE_COLUMNS = ["height_m", "weight_kg", "capture_rate", "base_egg_steps", "percent_male", "percent_female"]
FLAG_COLUMNS = ["is_sublegendary", "is_legendary", "is_mythical"]
TYPE_SCORE_COLUMNS = [
    "against_score_sum(normal/fire/water/electric/grass/ice/fighting/poison/ground)",
    "against_score_sum(flying/psychic/bug/rock/ghost/dragon/dark/steel/fairy)",
]
PREPROCESS_NUMERIC_COLUMNS = STAT_COLUMNS + PROFILE_COLUMNS + FLAG_COLUMNS + TYPE_SCORE_COLUMNS
LOG_TRANSFORM_COLUMNS = ["height_m", "weight_kg", "base_egg_steps"]
DERIVED_FEATURE_COLUMNS = [
    "height_m_log",
    "weight_kg_log",
    "base_egg_steps_log",
    "capture_rate_num",
    "has_secondary_type",
    "percent_male_num",
    "is_genderless",
    "percent_female_num",
    "has_mega_evolution",
    "has_gigantamax",
    "has_hidden_ability",
    "num_abilities",
    "evochain_length",
    "has_trade_evolution",
    "has_level_evolution",
    "stat_total_calc",
    "stat_range",
    "physical_bulk",
    "special_bulk",
    "attack_gap",
    "weight_height_ratio",
    "body_mass_proxy",
]
CORE_DERIVED_FEATURE_COLUMNS = {
    "capture_rate_num",
    "has_secondary_type",
    "percent_male_num",
    "is_genderless",
    "num_abilities",
    "evochain_length",
    "stat_total_calc",
    "physical_bulk",
    "special_bulk",
    "attack_gap",
}
TREE_DERIVED_FEATURE_COLUMNS = {
    "stat_total_calc",
    "stat_range",
    "physical_bulk",
    "special_bulk",
    "attack_gap",
    "weight_height_ratio",
    "body_mass_proxy",
    "has_secondary_type",
    "is_genderless",
    "has_mega_evolution",
    "has_gigantamax",
    "has_hidden_ability",
    "num_abilities",
    "evochain_length",
    "has_trade_evolution",
    "has_level_evolution",
}
MLP_DERIVED_FEATURE_COLUMNS = {
    "height_m_log",
    "weight_kg_log",
    "base_egg_steps_log",
    "capture_rate_num",
    "has_secondary_type",
    "is_genderless",
    "has_mega_evolution",
    "has_gigantamax",
    "has_hidden_ability",
    "num_abilities",
    "evochain_length",
    "physical_bulk",
    "special_bulk",
    "attack_gap",
}


def add_features(df: pd.DataFrame, feature_mode: str = "all") -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6

    for col in ["height_m", "weight_kg", "base_egg_steps"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(pd.to_numeric(df[col], errors="coerce").clip(lower=0))

    if "capture_rate" in df.columns:
        df["capture_rate_num"] = pd.to_numeric(
            df["capture_rate"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
            errors="coerce",
        )

    if "secondary_type" in df.columns:
        df["has_secondary_type"] = df["secondary_type"].notna().astype(int)
        df["secondary_type"] = df["secondary_type"].fillna("none")

    if "percent_male" in df.columns:
        male = pd.to_numeric(df["percent_male"], errors="coerce")
        df["percent_male_num"] = male
        df["is_genderless"] = male.isna().astype(int)

    if "percent_female" in df.columns:
        df["percent_female_num"] = pd.to_numeric(df["percent_female"], errors="coerce")

    for col, new_col in [
        ("mega_evolution", "has_mega_evolution"),
        ("gigantamax", "has_gigantamax"),
        ("abilities_hidden", "has_hidden_ability"),
    ]:
        if col in df.columns:
            df[new_col] = df[col].notna().astype(int)

    ability_cols = [c for c in ["abilities_0", "abilities_1", "abilities_2", "abilities_hidden"] if c in df.columns]
    if ability_cols:
        df["num_abilities"] = df[ability_cols].notna().sum(axis=1)

    evo_cols = [c for c in df.columns if c.startswith("evochain_")]
    if evo_cols:
        df["evochain_length"] = df[evo_cols].notna().sum(axis=1)
        evo_text = df[evo_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        df["has_trade_evolution"] = evo_text.str.contains("trade").astype(int)
        df["has_level_evolution"] = evo_text.str.contains("level").astype(int)

    stat_cols = [c for c in STAT_COLUMNS if c in df.columns]
    if len(stat_cols) == 6:
        stats = df[stat_cols].apply(pd.to_numeric, errors="coerce")
        df["stat_total_calc"] = stats.sum(axis=1)
        df["stat_range"] = stats.max(axis=1) - stats.min(axis=1)
        df["physical_bulk"] = stats["hp"] + stats["defense"]
        df["special_bulk"] = stats["hp"] + stats["sp_defense"]
        df["attack_gap"] = stats["attack"] - stats["sp_attack"]

    if {"height_m", "weight_kg"}.issubset(df.columns):
        height = pd.to_numeric(df["height_m"], errors="coerce")
        weight = pd.to_numeric(df["weight_kg"], errors="coerce")
        df["weight_height_ratio"] = weight / (height + eps)
        df["body_mass_proxy"] = weight / (height.pow(2) + eps)

    if feature_mode == "core":
        keep_columns = CORE_DERIVED_FEATURE_COLUMNS
    elif feature_mode == "tree":
        keep_columns = TREE_DERIVED_FEATURE_COLUMNS
    elif feature_mode == "mlp":
        keep_columns = MLP_DERIVED_FEATURE_COLUMNS
    else:
        keep_columns = None

    if keep_columns is not None:
        drop_columns = [col for col in DERIVED_FEATURE_COLUMNS if col not in keep_columns and col in df.columns]
        df = df.drop(columns=drop_columns)

    return df


def clean_description_tokens(words, use_domain_stopwords=False, use_strict_token_filter=False):
    cleaned_words = []
    for word in words:
        token_stop_words = DESCRIPTION_STOP_WORDS if use_domain_stopwords else stop_words
        if word in token_stop_words:
            continue
        if use_strict_token_filter:
            if len(word) < 3:
                continue
            if word.isdigit():
                continue
            if len(set(word)) == 1:
                continue
        cleaned_words.append(word)
    return cleaned_words


class PokemonDataset:
    def __init__(self, config=None):
        self.vocab = None
        self.config = config or {}
        self.preprocess_options = self.config.get("preprocess_options", {})
        self.label_column = self.config.get("label_column", "primary_type")
        self.feature_names = []
        self.categorical_label_maps = {}
        self.processed_cache = None
        self.raw_train_data = None
        self.raw_test_data = None

        train_data = self.load_data('train').sort_index().reset_index(drop=True)
        test_data = self.load_data('test').sort_index().reset_index(drop=True)
        self.raw_train_data = train_data
        self.raw_test_data = test_data

        self.mlp_columns = self.config.get(
            'mlp_columns',
            [col for col in train_data.columns if 'description' in col],
        )
        self.decision_tree_columns = self.config.get(
            'decision_tree_columns',
            list(set(train_data.columns) - set(self.mlp_columns) - set([self.label_column, 'id'])),
        )

        self.class_label_map = {
            label: idx for idx, label in enumerate(sorted(train_data[self.label_column].unique()))
        }

        self.mlp_train_data, self.dt_train_data, self.train_labels, _ = self.process_data(train_data, is_train=True)
        self.mlp_test_data, self.dt_test_data, _, self.test_ids = self.process_data(test_data, is_train=False)

    def load_data(self, option):
        file_path = f'data/{option}.csv'
        data = pd.read_csv(file_path)
        return data

    def process_data(self, data, is_train):
        ''' 데이터 전처리 함수 '''

        def process_text(text):
            ###################### EDIT: 텍스트 전처리 함수 ##########################
            # kaggle 모드에서는 PokemonFeatureBuilder가 description을 TF-IDF+SVD로 처리
            if pd.isna(text):
                return ""
            return str(text).lower()
            #####################################################################

        for dt_col in self.decision_tree_columns:
            ################## EDIT: Decision tree model에 이용할 column 전처리 #######
            if dt_col not in data.columns:
                continue
            if ptypes.is_string_dtype(data[dt_col]):
                data[dt_col] = data[dt_col].fillna("missing").astype(str)
            #######################################################################

        for mlp_col in self.mlp_columns:
            #################### EDIT: MLP model에 이용할 column 전처리 ###################
            if mlp_col not in data.columns:
                continue
            if ptypes.is_string_dtype(data[mlp_col]):
                data[mlp_col] = data[mlp_col].apply(process_text)
            ############################################################################

        mlp_data = None
        dt_data = None
        ###################### EDIT: 전처리 된 column들 추가 처리 (병합 등) ###################
        if self.processed_cache is None:
            if self.preprocess_options.get("use_kaggle_feature_builder", False):
                # DT/MLP 분리 feature + lookup + 타입조합 interaction 생성
                dt_train, dt_test, mlp_train, mlp_test = self.build_kaggle_features(
                    self.raw_train_data,
                    self.raw_test_data,
                )
            else:
                dt_train, dt_test = self.build_features(self.raw_train_data, self.raw_test_data)
                mlp_train = dt_train.astype(np.float32)
                mlp_test = dt_test.astype(np.float32)

            self.processed_cache = {
                "mlp_train_data": mlp_train,
                "dt_train_data": dt_train,
                "train_labels": self.raw_train_data[self.label_column].map(self.class_label_map).astype(int).values,
                "mlp_test_data": mlp_test,
                "dt_test_data": dt_test,
                "test_ids": self.raw_test_data["id"].values,
            }
        #################################################################################

        if is_train:
            data['label'] = data[self.label_column].map(self.class_label_map).astype(int)
            mlp_data = self.processed_cache["mlp_train_data"]
            dt_data = self.processed_cache["dt_train_data"]
            labels = data['label'].values
            ids = None
        else:
            mlp_data = self.processed_cache["mlp_test_data"]
            dt_data = self.processed_cache["dt_test_data"]
            labels = None
            ids = data['id'].values

        return mlp_data, dt_data, labels, ids

    def one_hot_vectorize(self, data, columns, is_train=True, max_features=3000, min_frequency=2):
        ''' 텍스트 원핫 벡터화 함수 (수정 불필요)'''

        if is_train:
            words = []
            for col in columns:
                words.extend([word for text in data[col] for word in str(text).split()])
            word_counts = Counter(words)
            sorted_words = sorted(word_counts.items(), key=lambda x: (-x[1], x[0]))
            limited_words = sorted_words[:max_features]
            self.vocab = {
                word: idx
                for idx, (word, _) in enumerate(limited_words)
                if word_counts[word] >= min_frequency
            }
            print(f"Vocabulary size: {len(self.vocab)} words")

        vocab_index = {word: idx for idx, word in enumerate(self.vocab)}
        for col in columns:
            col_vectors = np.zeros((len(data), len(vocab_index)), dtype=np.float32)
            for i, text in enumerate(data[col]):
                for word in str(text).split():
                    if word in vocab_index:
                        col_vectors[i, vocab_index[word]] = 1
            data[col] = list(col_vectors)
        return data

    def build_kaggle_features(self, train_data, test_data):
        y = train_data[self.label_column].map(self.class_label_map).astype(int).values
        self.feature_builder = self._make_feature_builder()
        self.feature_builder.fit(train_data, y)
        return (
            self.feature_builder.transform_dt(train_data),
            self.feature_builder.transform_dt(test_data),
            self.feature_builder.transform_mlp(train_data).astype(np.float32),
            self.feature_builder.transform_mlp(test_data).astype(np.float32),
        )

    def _make_feature_builder(self):
        return PokemonFeatureBuilder(
            label_to_id=self.class_label_map,
            dt_profile="full",
            mlp_profile="full",
            use_svd=self.preprocess_options.get("use_svd", True),
            tfidf_max_features=self.preprocess_options.get("tfidf_max_features", 500),
            svd_components=self.preprocess_options.get("svd_components", 30),
            lookup_mode=self.preprocess_options.get("lookup_mode", "fold_safe"),
            feature_ablation=self.preprocess_options.get("feature_ablation", "full"),
        )

    def build_validation_features(self, train_idx, valid_idx):
        fit_df = self.raw_train_data.iloc[train_idx].reset_index(drop=True)
        valid_df = self.raw_train_data.iloc[valid_idx].reset_index(drop=True)
        y_fit = self.train_labels[train_idx]
        y_valid = self.train_labels[valid_idx]

        builder = self._make_feature_builder()
        builder.fit(fit_df, y_fit)
        return (
            builder.transform_dt(fit_df),
            builder.transform_dt(valid_df),
            builder.transform_mlp(fit_df).astype(np.float32),
            builder.transform_mlp(valid_df).astype(np.float32),
            y_fit,
            y_valid,
        )

    def build_features(self, train_data, test_data):
        if self.preprocess_options.get("add_engineered_features", False):
            feature_mode = self.preprocess_options.get("derived_feature_mode", "all")
            train_data = add_features(train_data, feature_mode=feature_mode)
            test_data = add_features(test_data, feature_mode=feature_mode)

        feature_blocks = []

        if self.preprocess_options.get("use_numeric", True):
            train_numeric, test_numeric = self.build_numeric_features(train_data, test_data)
            feature_blocks.append((train_numeric, test_numeric))

        if self.preprocess_options.get("add_indicator_features", False):
            train_indicators = self.build_indicator_features(train_data)
            test_indicators = self.build_indicator_features(test_data)
            feature_blocks.append((train_indicators, test_indicators))

        if self.preprocess_options.get("use_categorical", False):
            train_categorical, test_categorical = self.build_categorical_features(train_data, test_data)
            feature_blocks.append((train_categorical, test_categorical))

        if self.preprocess_options.get("use_text", False):
            train_text, test_text = self.build_text_features(train_data, test_data)
            feature_blocks.append((train_text, test_text))

        if not feature_blocks:
            raise ValueError("At least one feature option must be enabled.")

        train_features = np.hstack([block[0] for block in feature_blocks])
        test_features = np.hstack([block[1] for block in feature_blocks])
        return train_features, test_features

    def build_numeric_features(self, train_data, test_data):
        if self.preprocess_options.get("clean_numeric", False):
            columns = [
                col
                for col in train_data.columns
                if col not in ["id", self.label_column]
                and col in test_data.columns
                and (pd.api.types.is_numeric_dtype(train_data[col]) or col in PREPROCESS_NUMERIC_COLUMNS)
            ]
            if self.preprocess_options.get("exclude_type_effectiveness", False):
                columns = [col for col in columns if col not in TYPE_SCORE_COLUMNS]
            train_numeric = self.clean_numeric_dataframe(train_data, columns)
            test_numeric = self.clean_numeric_dataframe(test_data, columns)
        else:
            columns = [
                col
                for col in train_data.select_dtypes(include=np.number).columns
                if col not in ["id", self.label_column] and col in test_data.columns
            ]
            train_numeric = train_data[columns].copy()
            test_numeric = test_data[columns].copy()

        if self.preprocess_options.get("log_transform_skewed", False):
            for col in LOG_TRANSFORM_COLUMNS:
                if col in train_numeric.columns:
                    train_numeric[col] = np.log1p(train_numeric[col].clip(lower=0))
                    test_numeric[col] = np.log1p(test_numeric[col].clip(lower=0))

        fill_value = self.preprocess_options.get("numeric_fill_value", 0)
        train_numeric = train_numeric.fillna(fill_value).astype(float)
        test_numeric = test_numeric.fillna(fill_value).astype(float)

        if self.preprocess_options.get("scale_numeric", False):
            scaler_name = self.preprocess_options.get("scaler", "robust")
            scaler = RobustScaler() if scaler_name == "robust" else StandardScaler()
            train_values = scaler.fit_transform(train_numeric)
            test_values = scaler.transform(test_numeric)
        else:
            train_values = train_numeric.values
            test_values = test_numeric.values

        self.feature_names.extend([f"num__{col}" for col in columns])
        return train_values, test_values

    def clean_numeric_dataframe(self, data, columns):
        numeric_data = pd.DataFrame(index=data.index)
        for col in columns:
            numeric_data[col] = data[col].apply(self.extract_first_number)
        return numeric_data

    @staticmethod
    def extract_first_number(value):
        if pd.isna(value):
            return np.nan
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        if match is None:
            return np.nan
        return float(match.group())

    def build_indicator_features(self, data):
        indicators = pd.DataFrame(index=data.index)
        indicators["has_secondary_type"] = data.get("secondary_type", pd.Series(index=data.index)).notna().astype(int)
        indicators["has_hidden_ability"] = data.get("abilities_hidden", pd.Series(index=data.index)).notna().astype(int)
        indicators["has_mega_evolution"] = (
            data.get("mega_evolution", pd.Series(index=data.index)).notna()
            | data.get("mega_evolution_alt", pd.Series(index=data.index)).notna()
        ).astype(int)
        indicators["has_gigantamax"] = data.get("gigantamax", pd.Series(index=data.index)).notna().astype(int)
        indicators["is_genderless"] = (
            data.get("percent_male", pd.Series(index=data.index)).isna()
            & data.get("percent_female", pd.Series(index=data.index)).isna()
        ).astype(int)

        evo_columns = [col for col in data.columns if col.startswith("evochain_")]
        indicators["evochain_length"] = data[evo_columns].notna().sum(axis=1) if evo_columns else 0

        description_columns = [col for col in data.columns if "description" in col]
        indicators["description_count"] = data[description_columns].notna().sum(axis=1) if description_columns else 0

        self.feature_names.extend([f"ind__{col}" for col in indicators.columns])
        return indicators.astype(float).values

    def build_categorical_features(self, train_data, test_data):
        categorical_columns = self.preprocess_options.get(
            "categorical_columns",
            ["gen", "secondary_type", "abilities_0", "abilities_1", "abilities_hidden"],
        )
        categorical_columns = [
            col for col in categorical_columns if col in train_data.columns and col in test_data.columns
        ]

        train_categorical = train_data[categorical_columns].fillna("none").astype(str)
        test_categorical = test_data[categorical_columns].fillna("none").astype(str)

        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

        train_values = encoder.fit_transform(train_categorical)
        test_values = encoder.transform(test_categorical)
        self.feature_names.extend([f"cat__{name}" for name in encoder.get_feature_names_out(categorical_columns)])
        return train_values, test_values

    def build_text_features(self, train_data, test_data):
        description_columns = [col for col in train_data.columns if "description" in col and col in test_data.columns]
        use_domain_stopwords = self.preprocess_options.get("use_domain_stopwords", False)
        use_strict_token_filter = self.preprocess_options.get("use_strict_token_filter", False)
        train_text = self.combine_description_text(
            train_data, description_columns, use_domain_stopwords, use_strict_token_filter,
        )
        test_text = self.combine_description_text(
            test_data, description_columns, use_domain_stopwords, use_strict_token_filter,
        )

        vectorizer = TfidfVectorizer(
            max_features=self.preprocess_options.get("text_max_features", 500),
            min_df=self.preprocess_options.get("text_min_df", 2),
            max_df=self.preprocess_options.get("text_max_df", 1.0),
            ngram_range=self.preprocess_options.get("text_ngram_range", (1, 1)),
            stop_words=self.preprocess_options.get("text_stop_words", None),
            sublinear_tf=self.preprocess_options.get("text_sublinear_tf", True),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        )
        train_values = vectorizer.fit_transform(train_text).toarray()
        test_values = vectorizer.transform(test_text).toarray()
        self.feature_names.extend([f"text__{name}" for name in vectorizer.get_feature_names_out()])
        return train_values, test_values

    @staticmethod
    def combine_description_text(data, description_columns, use_domain_stopwords=False, use_strict_token_filter=False):
        if not description_columns:
            return pd.Series([""] * len(data), index=data.index)

        return (
            data[description_columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .str.lower()
            .str.replace(r"[^a-z0-9\s]", " ", regex=True)
            .str.split()
            .apply(
                lambda words: " ".join(
                    clean_description_tokens(words, use_domain_stopwords, use_strict_token_filter)
                )
            )
        )

    @staticmethod
    def build_legacy_fold_features(train_df, valid_df, preprocess_options):
        label_column = "primary_type"
        train_df = train_df.copy()
        valid_df = valid_df.copy()

        dataset = PokemonDataset.__new__(PokemonDataset)
        dataset.vocab = None
        dataset.config = {"label_column": label_column, "preprocess_options": preprocess_options}
        dataset.preprocess_options = preprocess_options
        dataset.label_column = label_column
        dataset.feature_names = []
        dataset.categorical_label_maps = {}
        dataset.processed_cache = None
        dataset.class_label_map = {
            label: idx for idx, label in enumerate(sorted(train_df[label_column].unique()))
        }

        train_features, valid_features = dataset.build_features(train_df, valid_df)
        return train_features, valid_features.astype(np.float32)
