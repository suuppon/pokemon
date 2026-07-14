from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import StratifiedKFold
except ImportError:
    StratifiedKFold = None

try:
    import seaborn as sns
except ImportError:
    sns = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
OUTPUT_DIR = PROJECT_ROOT / "eda_outputs"

TARGET_COLUMN = "primary_type"
STAT_COLUMNS = ["hp", "attack", "defense", "sp_attack", "sp_defense", "speed"]
PROFILE_COLUMNS = ["height_m", "weight_kg", "capture_rate", "base_egg_steps"]
FLAG_COLUMNS = ["is_sublegendary", "is_legendary", "is_mythical"]
TYPE_SCORE_COLUMNS = [
    "against_score_sum(normal/fire/water/electric/grass/ice/fighting/poison/ground)",
    "against_score_sum(flying/psychic/bug/rock/ghost/dragon/dark/steel/fairy)",
]
TYPE_SCORE_LABELS = {
    TYPE_SCORE_COLUMNS[0]: "against_group_1",
    TYPE_SCORE_COLUMNS[1]: "against_group_2",
}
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
ENGINEERED_NUMERIC_FEATURE_COLUMNS = [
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
    "lookup_support",
    "lookup_nunique",
    "lookup_purity",
    "lookup_is_unique",
] + TYPE_KEYWORD_COUNT_COLUMNS + [
    "type_keyword_max_count",
    "type_keyword_total",
    "type_keyword_margin",
]
ENGINEERED_CATEGORICAL_FEATURE_COLUMNS = [
    "against_pair",
    "secondary_against_pair",
    "ability_against_pair",
    "evo_against_pair",
    "lookup_majority_type",
    "type_keyword_argmax",
]
DERIVED_EDA_NUMERIC_COLUMNS = [
    "gen_number",
    "stat_total_calc",
    "offense_total",
    "defense_total",
    "physical_bulk",
    "special_bulk",
    "attack_gap",
    "stat_range",
    "weight_height_ratio",
    "body_mass_proxy",
    "has_secondary_type",
    "has_special_form",
    "num_abilities",
    "evochain_length",
    "has_trade_evolution",
    "has_level_evolution",
    "has_stone_or_item_evolution",
    "has_friendship_evolution",
    "description_count",
    "description_char_count",
    "is_legendary_or_mythical",
]
EDA_NUMERIC_COLUMNS = STAT_COLUMNS + PROFILE_COLUMNS + FLAG_COLUMNS + TYPE_SCORE_COLUMNS
POKEMON_TYPES = [
    "normal",
    "fire",
    "water",
    "electric",
    "grass",
    "ice",
    "fighting",
    "poison",
    "ground",
    "flying",
    "psychic",
    "bug",
    "rock",
    "ghost",
    "dragon",
    "dark",
    "steel",
    "fairy",
]
GENERATION_MAP = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
}
DESCRIPTION_STOP_WORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "its",
    "are",
    "can",
    "pokemon",
    "pokémon",
    "pokmon",
    "when",
    "from",
    "will",
    "they",
    "their",
    "have",
    "has",
    "into",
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
    "even",
    "very",
    "then",
    "than",
    "there",
    "where",
}


def setup_plot_style():
    if sns is not None:
        sns.set_theme(style="whitegrid", palette="Set2")
    else:
        plt.style.use("ggplot")


def save_current_figure(file_name):
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / file_name, dpi=150, bbox_inches="tight")
    plt.close()


def extract_first_number(value):
    if pd.isna(value):
        return pd.NA

    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if match is None:
        return pd.NA
    return float(match.group())


def clean_numeric_columns(data):
    data = data.copy()
    for col in EDA_NUMERIC_COLUMNS:
        if col in data.columns:
            data[col] = data[col].apply(extract_first_number).astype("Float64")
    return data


def to_numeric_series(data, col):
    if col not in data.columns:
        return pd.Series(np.nan, index=data.index, dtype="float64")
    return pd.to_numeric(data[col], errors="coerce")


def add_pokemon_eda_features(data):
    data = data.copy()
    eps = 1e-6

    if "gen" in data.columns:
        data["gen_number"] = data["gen"].astype(str).map(GENERATION_MAP).astype("Float64")

    if all(col in data.columns for col in STAT_COLUMNS):
        stats = data[STAT_COLUMNS].apply(pd.to_numeric, errors="coerce")
        data["stat_total_calc"] = stats.sum(axis=1, min_count=1)
        data["stat_total"] = data["stat_total_calc"]
        data["offense_total"] = stats["attack"] + stats["sp_attack"]
        data["bulk_total"] = stats["hp"] + stats["defense"] + stats["sp_defense"]
        data["defense_total"] = stats["hp"] + stats["defense"] + stats["sp_defense"]
        data["physical_bulk"] = stats["hp"] + stats["defense"]
        data["special_bulk"] = stats["hp"] + stats["sp_defense"]
        data["attack_gap"] = stats["attack"] - stats["sp_attack"]
        data["physical_bias"] = data["attack_gap"]
        data["defense_bias"] = stats["defense"] - stats["sp_defense"]
        data["attack_ratio"] = stats["attack"] / (stats["sp_attack"] + eps)
        data["defense_ratio"] = stats["defense"] / (stats["sp_defense"] + eps)
        data["speed_share"] = stats["speed"] / (data["stat_total"] + eps)
        data["offense_share"] = data["offense_total"] / (data["stat_total"] + eps)
        data["bulk_share"] = data["bulk_total"] / (data["stat_total"] + eps)
        data["stat_range"] = stats.max(axis=1) - stats.min(axis=1)

    if {"height_m", "weight_kg"}.issubset(data.columns):
        height = to_numeric_series(data, "height_m")
        weight = to_numeric_series(data, "weight_kg")
        data["weight_height_ratio"] = weight / (height + eps)
        data["height_weight_ratio"] = data["weight_height_ratio"]
        data["body_mass_proxy"] = weight / (height.pow(2) + eps)
        data["height_m_log1p"] = np.log1p(height.clip(lower=0))
        data["weight_kg_log1p"] = np.log1p(weight.clip(lower=0))
        data["height_weight_ratio_log1p"] = np.log1p(data["height_weight_ratio"].clip(lower=0))

    if all(col in data.columns for col in TYPE_SCORE_COLUMNS):
        score_1, score_2 = TYPE_SCORE_COLUMNS
        score_pair = (
            data[score_1].astype(float).round(4).astype(str)
            + "_"
            + data[score_2].astype(float).round(4).astype(str)
        )
        data["against_pair"] = score_pair
        data["against_total"] = data[score_1] + data[score_2]
        data["against_gap"] = data[score_1] - data[score_2]
        data["against_ratio"] = data[score_1] / (data[score_2] + eps)
    else:
        score_pair = pd.Series("missing", index=data.index)

    if "secondary_type" in data.columns:
        secondary_type = data["secondary_type"].astype("string").str.strip()
        data["has_secondary_type"] = secondary_type.notna().astype(int)
        data["secondary_type_clean"] = secondary_type.fillna("no_secondary")
        data["secondary_against_pair"] = data["secondary_type_clean"].astype(str) + "_" + score_pair
    else:
        data["secondary_type_clean"] = "no_secondary"
        data["secondary_against_pair"] = "no_secondary_" + score_pair

    form_columns = [
        col
        for col in ["mega_evolution", "mega_evolution_alt", "gigantamax"]
        if col in data.columns
    ]
    data["has_special_form"] = (
        data[form_columns].notna().any(axis=1).astype(int)
        if form_columns
        else 0
    )

    ability_columns = [col for col in data.columns if col.startswith("abilities_")]
    data["num_abilities"] = (
        data[ability_columns].notna().sum(axis=1)
        if ability_columns
        else 0
    )
    ability_0 = (
        data["abilities_0"].fillna("missing").astype(str).str.strip().replace("", "missing")
        if "abilities_0" in data.columns
        else pd.Series("missing", index=data.index)
    )
    data["ability_against_pair"] = ability_0 + "_" + score_pair

    evo_columns = [col for col in data.columns if col.startswith("evochain_")]
    if evo_columns:
        data["evochain_length"] = data[evo_columns].notna().sum(axis=1)
        evo_text = (
            data[evo_columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .str.lower()
        )
        data["has_trade_evolution"] = evo_text.str.contains("trade").astype(int)
        data["has_level_evolution"] = evo_text.str.contains("level").astype(int)
        data["has_stone_or_item_evolution"] = evo_text.str.contains(
            "stone|use|protector|scale|claw|fang|coat|disc|sachet|sweet|teapot",
            regex=True,
        ).astype(int)
        data["has_friendship_evolution"] = evo_text.str.contains(
            "happiness|friendship|affection",
            regex=True,
        ).astype(int)
        evo_0 = data.get("evochain_0", pd.Series(index=data.index)).fillna("missing").astype(str).str.strip().replace("", "missing")
        data["evo_against_pair"] = evo_0 + "_" + score_pair
    else:
        data["evochain_length"] = 0
        data["has_trade_evolution"] = 0
        data["has_level_evolution"] = 0
        data["has_stone_or_item_evolution"] = 0
        data["has_friendship_evolution"] = 0
        data["evo_against_pair"] = "missing_" + score_pair

    description_columns = [col for col in data.columns if "description" in col]
    if description_columns:
        descriptions = data[description_columns].fillna("").astype(str)
        data["description_count"] = data[description_columns].notna().sum(axis=1)
        data["description_char_count"] = descriptions.agg(" ".join, axis=1).str.len()
        combined_text = descriptions.agg(" ".join, axis=1)
    else:
        data["description_count"] = 0
        data["description_char_count"] = 0
        combined_text = pd.Series("", index=data.index)

    if "classification" in data.columns:
        combined_text = data["classification"].fillna("").astype(str) + " " + combined_text
    combined_text = combined_text.str.lower()
    keyword_count_matrix = []
    for type_name, keywords in TYPE_KEYWORDS.items():
        pattern = r"\b(" + "|".join(re.escape(word) for word in keywords) + r")\b"
        count = combined_text.str.count(pattern)
        data[f"kw_{type_name}_count"] = count
        keyword_count_matrix.append(count.to_numpy())
    keyword_count_matrix = np.vstack(keyword_count_matrix).T
    data["type_keyword_max_count"] = keyword_count_matrix.max(axis=1)
    data["type_keyword_total"] = keyword_count_matrix.sum(axis=1)
    sorted_keyword_counts = np.sort(keyword_count_matrix, axis=1)
    data["type_keyword_margin"] = sorted_keyword_counts[:, -1] - sorted_keyword_counts[:, -2]
    keyword_names = np.array(list(TYPE_KEYWORDS.keys()))
    keyword_argmax = keyword_names[np.argmax(keyword_count_matrix, axis=1)]
    data["type_keyword_argmax"] = np.where(data["type_keyword_max_count"] > 0, keyword_argmax, "none")

    legendary_columns = [col for col in FLAG_COLUMNS if col in data.columns]
    data["is_legendary_or_mythical"] = (
        data[legendary_columns].fillna(0).astype(float).any(axis=1).astype(int)
        if legendary_columns
        else 0
    )
    data["legendary_status"] = np.select(
        [
            data.get("is_mythical", pd.Series(0, index=data.index)).fillna(0).astype(float).eq(1),
            data.get("is_legendary", pd.Series(0, index=data.index)).fillna(0).astype(float).eq(1),
            data.get("is_sublegendary", pd.Series(0, index=data.index)).fillna(0).astype(float).eq(1),
        ],
        ["mythical", "legendary", "sublegendary"],
        default="ordinary",
    )

    return data


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return (
        add_pokemon_eda_features(clean_numeric_columns(train)),
        add_pokemon_eda_features(clean_numeric_columns(test)),
    )


def print_basic_summary(train, test):
    print("=== Dataset Shape ===")
    print(f"train: {train.shape}")
    print(f"test : {test.shape}")

    print("\n=== Train Columns ===")
    print(train.columns.tolist())

    print("\n=== Target Distribution ===")
    print(train[TARGET_COLUMN].value_counts())

    print("\n=== Numeric Summary ===")
    numeric_columns = train.select_dtypes(include="number").columns
    print(train[numeric_columns].describe().T)

    print("\n=== Missing Values (Top 20) ===")
    missing = train.isna().sum().sort_values(ascending=False)
    print(missing[missing > 0].head(20))


def save_dataframe(data, file_name):
    OUTPUT_DIR.mkdir(exist_ok=True)
    data.to_csv(OUTPUT_DIR / file_name, index=True)


def get_outlier_rate(series):
    values = series.dropna().astype(float)
    if values.empty:
        return pd.NA

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0.0

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return ((values < lower_bound) | (values > upper_bound)).mean()


def most_common_value(series):
    counts = series.dropna().astype(str).str.strip().replace("", pd.NA).dropna().value_counts()
    if counts.empty:
        return pd.NA
    return counts.index[0]


def compute_eta_squared_by_target(data, numeric_columns, target_column):
    rows = []
    target = data[target_column]

    for col in numeric_columns:
        values = pd.to_numeric(data[col], errors="coerce")
        valid = values.notna() & target.notna()
        values = values[valid]
        groups = target[valid]

        if values.empty or values.nunique() <= 1:
            continue

        grand_mean = values.mean()
        total_ss = ((values - grand_mean) ** 2).sum()
        if total_ss == 0:
            continue

        between_ss = 0.0
        for _, group_values in values.groupby(groups):
            between_ss += len(group_values) * (group_values.mean() - grand_mean) ** 2

        rows.append(
            {
                "feature": col,
                "eta_squared": between_ss / total_ss,
                "overall_mean": grand_mean,
                "missing_rate": data[col].isna().mean(),
            }
        )

    return pd.DataFrame(rows).sort_values("eta_squared", ascending=False)


def compute_cramers_v(confusion):
    observed = confusion.to_numpy(dtype=float)
    total = observed.sum()
    if total == 0:
        return np.nan

    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / total
    valid = expected > 0
    chi_square = ((observed - expected) ** 2 / np.where(valid, expected, 1)).sum()
    phi_square = chi_square / total
    rows, cols = observed.shape
    denominator = min(rows - 1, cols - 1)
    if denominator <= 0:
        return np.nan
    return np.sqrt(phi_square / denominator)


def compute_categorical_target_association(data, target_column):
    candidate_columns = [
        "gen",
        "secondary_type_clean",
        "classification",
        "abilities_0",
        "abilities_1",
        "abilities_hidden",
        "legendary_status",
    ]
    candidate_columns += [col for col in data.columns if col.startswith("evochain_")]
    rows = []

    for col in candidate_columns:
        if col not in data.columns or col == target_column:
            continue
        series = data[col].fillna("missing").astype(str).str.strip().replace("", "missing")
        confusion = pd.crosstab(series, data[target_column])
        rows.append(
            {
                "feature": col,
                "cramers_v": compute_cramers_v(confusion),
                "unique_count": series.nunique(dropna=True),
                "top_value": series.value_counts().index[0],
                "top_value_rate": series.value_counts(normalize=True).iloc[0],
            }
        )

    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False)


def make_lookup_key(data):
    return (
        data["secondary_type_clean"].fillna("no_secondary").astype(str)
        + "_"
        + data[TYPE_SCORE_COLUMNS[0]].astype(float).round(4).astype(str)
        + "_"
        + data[TYPE_SCORE_COLUMNS[1]].astype(float).round(4).astype(str)
    )


def fit_lookup_table(data):
    lookup = {}
    keys = make_lookup_key(data)
    source = pd.DataFrame({"key": keys, TARGET_COLUMN: data[TARGET_COLUMN].to_numpy()})
    for key, group in source.groupby("key"):
        counts = group[TARGET_COLUMN].value_counts()
        support = int(counts.sum())
        nunique = int(counts.size)
        lookup[key] = {
            "lookup_support": support,
            "lookup_nunique": nunique,
            "lookup_purity": float(counts.iloc[0] / support) if support else 0.0,
            "lookup_majority_type": counts.index[0] if support else "missing",
            "lookup_is_unique": int(nunique == 1),
        }
    return lookup


def apply_lookup_table(data, lookup):
    defaults = {
        "lookup_support": 0,
        "lookup_nunique": 0,
        "lookup_purity": 0.0,
        "lookup_majority_type": "missing",
        "lookup_is_unique": 0,
    }
    data = data.copy()
    keys = make_lookup_key(data)
    for col in ["lookup_support", "lookup_nunique", "lookup_purity", "lookup_majority_type", "lookup_is_unique"]:
        data[col] = [lookup.get(key, defaults)[col] for key in keys]
    return data


def add_oof_lookup_features(data, n_splits=5, random_state=42):
    data = data.copy()
    if TARGET_COLUMN not in data.columns:
        return apply_lookup_table(data, {})

    labels = data[TARGET_COLUMN]
    min_class_count = labels.value_counts().min()
    if StratifiedKFold is None or min_class_count < 2:
        return apply_lookup_table(data, fit_lookup_table(data))

    n_splits = min(n_splits, int(min_class_count))
    for col in ["lookup_support", "lookup_nunique", "lookup_purity", "lookup_majority_type", "lookup_is_unique"]:
        data[col] = np.nan if col != "lookup_majority_type" else "missing"

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, valid_idx in splitter.split(data, labels):
        lookup = fit_lookup_table(data.iloc[train_idx])
        valid_features = apply_lookup_table(data.iloc[valid_idx], lookup)
        data.loc[data.index[valid_idx], ["lookup_support", "lookup_nunique", "lookup_purity", "lookup_majority_type", "lookup_is_unique"]] = (
            valid_features[["lookup_support", "lookup_nunique", "lookup_purity", "lookup_majority_type", "lookup_is_unique"]].to_numpy()
        )

    data["lookup_support"] = pd.to_numeric(data["lookup_support"], errors="coerce").fillna(0)
    data["lookup_nunique"] = pd.to_numeric(data["lookup_nunique"], errors="coerce").fillna(0)
    data["lookup_purity"] = pd.to_numeric(data["lookup_purity"], errors="coerce").fillna(0)
    data["lookup_is_unique"] = pd.to_numeric(data["lookup_is_unique"], errors="coerce").fillna(0)
    return data


def compute_numeric_engineered_significance(data):
    rows = []
    target = data[TARGET_COLUMN]
    num_groups = target.nunique()
    for col in [col for col in ENGINEERED_NUMERIC_FEATURE_COLUMNS if col in data.columns]:
        values = pd.to_numeric(data[col], errors="coerce")
        valid = values.notna() & target.notna()
        values = values[valid]
        groups = target[valid]
        if values.empty or values.nunique() <= 1:
            continue

        grand_mean = values.mean()
        total_ss = ((values - grand_mean) ** 2).sum()
        between_ss = 0.0
        within_ss = 0.0
        for _, group_values in values.groupby(groups):
            group_mean = group_values.mean()
            between_ss += len(group_values) * (group_mean - grand_mean) ** 2
            within_ss += ((group_values - group_mean) ** 2).sum()

        df_between = max(num_groups - 1, 1)
        df_within = max(len(values) - num_groups, 1)
        f_stat = (between_ss / df_between) / (within_ss / df_within) if within_ss > 0 else np.inf
        rows.append(
            {
                "feature": col,
                "feature_kind": "numeric_engineered",
                "eta_squared": between_ss / total_ss if total_ss > 0 else 0.0,
                "anova_f": f_stat,
                "missing_rate": data[col].isna().mean(),
                "unique_count": values.nunique(),
            }
        )
    columns = ["feature", "feature_kind", "eta_squared", "anova_f", "missing_rate", "unique_count"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["eta_squared", "anova_f"], ascending=False)


def compute_categorical_engineered_significance(data):
    rows = []
    for col in [col for col in ENGINEERED_CATEGORICAL_FEATURE_COLUMNS if col in data.columns]:
        series = data[col].fillna("missing").astype(str).str.strip().replace("", "missing")
        confusion = pd.crosstab(series, data[TARGET_COLUMN])
        row_purity = confusion.max(axis=1) / confusion.sum(axis=1).replace(0, np.nan)
        rows.append(
            {
                "feature": col,
                "feature_kind": "categorical_engineered",
                "cramers_v": compute_cramers_v(confusion),
                "unique_count": series.nunique(dropna=True),
                "top_value_rate": series.value_counts(normalize=True).iloc[0],
                "mean_group_purity": row_purity.mean(),
                "max_group_purity": row_purity.max(),
                "median_group_support": confusion.sum(axis=1).median(),
            }
        )
    columns = [
        "feature",
        "feature_kind",
        "cramers_v",
        "unique_count",
        "top_value_rate",
        "mean_group_purity",
        "max_group_purity",
        "median_group_support",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["cramers_v", "mean_group_purity"], ascending=False)


def export_engineered_feature_significance(train):
    significance_data = add_oof_lookup_features(train)
    numeric_significance = compute_numeric_engineered_significance(significance_data)
    categorical_significance = compute_categorical_engineered_significance(significance_data)
    save_dataframe(numeric_significance, "engineered_numeric_feature_significance.csv")
    save_dataframe(categorical_significance, "engineered_categorical_feature_significance.csv")

    numeric_overview = numeric_significance.rename(columns={"eta_squared": "association_score"})
    categorical_overview = categorical_significance.rename(columns={"cramers_v": "association_score"})
    overview_columns = ["feature", "feature_kind", "association_score", "unique_count"]
    overview = pd.concat(
        [
            numeric_overview[[col for col in overview_columns if col in numeric_overview.columns]],
            categorical_overview[[col for col in overview_columns if col in categorical_overview.columns]],
        ],
        ignore_index=True,
    ).sort_values("association_score", ascending=False)
    save_dataframe(overview, "engineered_feature_significance_overview.csv")
    return significance_data, numeric_significance, categorical_significance, overview


def get_description_columns(data):
    return [col for col in data.columns if "description" in col]


def tokenize_description_text(text):
    words = re.findall(r"[a-z]{3,}", str(text).lower())
    return sorted({word for word in words if word not in DESCRIPTION_STOP_WORDS})


def build_description_token_presence(data):
    description_columns = get_description_columns(data)
    if not description_columns:
        return pd.DataFrame(columns=[TARGET_COLUMN, "token"])

    combined_text = (
        data[description_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )
    rows = []
    for target, text in zip(data[TARGET_COLUMN], combined_text):
        for token in tokenize_description_text(text):
            rows.append({TARGET_COLUMN: target, "token": token})
    return pd.DataFrame(rows)


def compute_description_type_association(data, min_doc_count=3, top_n_per_type=20):
    token_presence = build_description_token_presence(data)
    if token_presence.empty:
        return pd.DataFrame()

    token_type_counts = pd.crosstab(token_presence["token"], token_presence[TARGET_COLUMN])
    token_doc_counts = token_type_counts.sum(axis=1)
    token_type_counts = token_type_counts.loc[token_doc_counts >= min_doc_count]
    type_counts = data[TARGET_COLUMN].value_counts()
    total_docs = len(data)
    rows = []

    for token, counts in token_type_counts.iterrows():
        token_total = counts.sum()
        for type_name in token_type_counts.columns:
            type_total = type_counts[type_name]
            other_total = total_docs - type_total
            in_type_with_token = counts[type_name]
            out_type_with_token = token_total - in_type_with_token
            in_type_without_token = type_total - in_type_with_token
            out_type_without_token = other_total - out_type_with_token
            denominator = (
                token_total
                * (total_docs - token_total)
                * type_total
                * other_total
            )
            chi_square = (
                total_docs
                * (
                    in_type_with_token * out_type_without_token
                    - out_type_with_token * in_type_without_token
                )
                ** 2
                / denominator
                if denominator > 0
                else 0.0
            )
            type_rate = in_type_with_token / type_total
            other_rate = out_type_with_token / other_total if other_total else 0.0
            log_odds = np.log((in_type_with_token + 0.5) / (in_type_without_token + 0.5)) - np.log(
                (out_type_with_token + 0.5) / (out_type_without_token + 0.5)
            )

            rows.append(
                {
                    "primary_type": type_name,
                    "token": token,
                    "type_doc_count": type_total,
                    "token_doc_count": token_total,
                    "token_count_in_type": in_type_with_token,
                    "type_token_rate": type_rate,
                    "other_type_token_rate": other_rate,
                    "lift_vs_other_types": (type_rate + 1e-6) / (other_rate + 1e-6),
                    "log_odds": log_odds,
                    "chi_square": chi_square,
                }
            )

    association = pd.DataFrame(rows)
    association = association.sort_values(
        ["primary_type", "chi_square", "lift_vs_other_types"],
        ascending=[True, False, False],
    )
    return association.groupby("primary_type").head(top_n_per_type).reset_index(drop=True)


def export_numeric_eda(train, test):
    numeric_columns = [
        col
        for col in EDA_NUMERIC_COLUMNS + DERIVED_EDA_NUMERIC_COLUMNS
        if col in train.columns
    ]
    common_numeric_columns = [col for col in numeric_columns if col in test.columns]

    numeric_summary = train[numeric_columns].astype(float).describe().T
    numeric_summary["missing_count"] = train[numeric_columns].isna().sum()
    numeric_summary["missing_rate"] = train[numeric_columns].isna().mean()
    numeric_summary["skew"] = train[numeric_columns].astype(float).skew()
    numeric_summary["outlier_rate_iqr"] = train[numeric_columns].apply(get_outlier_rate)
    save_dataframe(numeric_summary, "numeric_summary.csv")

    missing_summary = pd.DataFrame(
        {
            "missing_count": train.isna().sum(),
            "missing_rate": train.isna().mean(),
            "dtype": train.dtypes.astype(str),
            "unique_count": train.nunique(dropna=True),
        }
    ).sort_values("missing_rate", ascending=False)
    save_dataframe(missing_summary, "missing_summary.csv")

    target_distribution = train[TARGET_COLUMN].value_counts().to_frame("count")
    target_distribution["rate"] = target_distribution["count"] / len(train)
    save_dataframe(target_distribution, "target_distribution.csv")

    type_generation_counts = pd.crosstab(train["gen"], train[TARGET_COLUMN])
    save_dataframe(type_generation_counts, "type_generation_counts.csv")

    average_stats_by_type = train.groupby(TARGET_COLUMN)[STAT_COLUMNS].mean().astype(float)
    save_dataframe(average_stats_by_type, "average_stats_by_type.csv")

    correlation_matrix = train[numeric_columns].astype(float).corr()
    save_dataframe(correlation_matrix, "correlation_matrix.csv")

    numeric_target_association = compute_eta_squared_by_target(
        train,
        numeric_columns,
        TARGET_COLUMN,
    )
    save_dataframe(numeric_target_association, "primary_type_numeric_association_eta_squared.csv")

    categorical_target_association = compute_categorical_target_association(train, TARGET_COLUMN)
    save_dataframe(categorical_target_association, "primary_type_categorical_association_cramers_v.csv")

    description_type_association = compute_description_type_association(train)
    save_dataframe(description_type_association, "primary_type_description_token_association.csv")

    export_engineered_feature_significance(train)

    train_test_summary = pd.DataFrame(index=common_numeric_columns)
    train_test_summary["train_mean"] = train[common_numeric_columns].astype(float).mean()
    train_test_summary["test_mean"] = test[common_numeric_columns].astype(float).mean()
    train_test_summary["mean_diff"] = train_test_summary["test_mean"] - train_test_summary["train_mean"]
    train_test_summary["mean_diff_rate"] = train_test_summary["mean_diff"] / train_test_summary["train_mean"].replace(0, pd.NA)
    train_test_summary["train_missing_rate"] = train[common_numeric_columns].isna().mean()
    train_test_summary["test_missing_rate"] = test[common_numeric_columns].isna().mean()
    save_dataframe(train_test_summary, "train_test_numeric_summary.csv")

    categorical_columns = train.select_dtypes(include=["object", "category"]).columns
    categorical_summary = pd.DataFrame(
        {
            "missing_rate": train[categorical_columns].isna().mean(),
            "unique_count": train[categorical_columns].nunique(dropna=True),
            "top_value_rate": train[categorical_columns].apply(
                lambda col: col.value_counts(normalize=True, dropna=True).iloc[0]
                if not col.value_counts(dropna=True).empty
                else pd.NA
            ),
        }
    ).sort_values(["missing_rate", "unique_count"], ascending=[False, False])
    save_dataframe(categorical_summary, "categorical_summary.csv")

    type_summary = train.groupby(TARGET_COLUMN).agg(
        count=(TARGET_COLUMN, "size"),
        secondary_type_rate=("has_secondary_type", "mean"),
        avg_stat_total=("stat_total_calc", "mean"),
        median_capture_rate=("capture_rate", "median"),
        avg_speed=("speed", "mean"),
        avg_attack_gap=("attack_gap", "mean"),
        avg_physical_bulk=("physical_bulk", "mean"),
        avg_special_bulk=("special_bulk", "mean"),
        legendary_or_mythical_rate=("is_legendary_or_mythical", "mean"),
        special_form_rate=("has_special_form", "mean"),
        avg_num_abilities=("num_abilities", "mean"),
        avg_evochain_length=("evochain_length", "mean"),
        trade_evolution_rate=("has_trade_evolution", "mean"),
        level_evolution_rate=("has_level_evolution", "mean"),
        stone_or_item_evolution_rate=("has_stone_or_item_evolution", "mean"),
        friendship_evolution_rate=("has_friendship_evolution", "mean"),
    )
    if "secondary_type" in train.columns:
        type_summary["most_common_secondary_type"] = train.groupby(TARGET_COLUMN)["secondary_type"].apply(most_common_value)
    if "abilities_0" in train.columns:
        type_summary["most_common_primary_ability"] = train.groupby(TARGET_COLUMN)["abilities_0"].apply(most_common_value)
    save_dataframe(type_summary.sort_values("count", ascending=False), "pokemon_type_domain_summary.csv")

    type_pair_counts = pd.crosstab(train[TARGET_COLUMN], train["secondary_type_clean"])
    save_dataframe(type_pair_counts, "pokemon_type_pair_counts.csv")

    generation_type_rate = pd.crosstab(
        train["gen"],
        train[TARGET_COLUMN],
        normalize="index",
    )
    generation_type_rate = generation_type_rate.reindex(
        sorted(generation_type_rate.index, key=lambda value: GENERATION_MAP.get(str(value), 99))
    )
    save_dataframe(generation_type_rate, "pokemon_generation_type_rate.csv")

    evolution_columns = [
        "has_trade_evolution",
        "has_level_evolution",
        "has_stone_or_item_evolution",
        "has_friendship_evolution",
    ]
    evolution_summary = train.groupby(TARGET_COLUMN)[evolution_columns].mean()
    save_dataframe(evolution_summary, "pokemon_evolution_method_by_type.csv")


def plot_target_distribution(train):
    plt.figure(figsize=(12, 6))
    order = train[TARGET_COLUMN].value_counts().index
    if sns is not None:
        sns.countplot(data=train, x=TARGET_COLUMN, order=order)
    else:
        train[TARGET_COLUMN].value_counts().loc[order].plot(kind="bar")
    plt.title("Primary Type Distribution")
    plt.xlabel("Primary Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    save_current_figure("01_primary_type_distribution.png")


def plot_generation_distribution(train):
    plt.figure(figsize=(10, 5))
    order = sorted(train["gen"].dropna().unique(), key=lambda value: GENERATION_MAP.get(str(value), 99))
    if sns is not None:
        sns.countplot(data=train, x="gen", order=order)
    else:
        train["gen"].value_counts().reindex(order).plot(kind="bar")
    plt.title("Pokemon Count by Generation")
    plt.xlabel("Generation")
    plt.ylabel("Count")
    save_current_figure("02_generation_distribution.png")


def plot_type_by_generation(train):
    type_gen = pd.crosstab(train["gen"], train[TARGET_COLUMN])
    type_gen = type_gen.reindex(
        sorted(type_gen.index, key=lambda value: GENERATION_MAP.get(str(value), 99))
    )
    plt.figure(figsize=(14, 7))
    if sns is not None:
        sns.heatmap(type_gen, cmap="YlGnBu", linewidths=0.5)
    else:
        plt.imshow(type_gen, aspect="auto", cmap="YlGnBu")
        plt.colorbar(label="Count")
        plt.xticks(range(len(type_gen.columns)), type_gen.columns, rotation=45, ha="right")
        plt.yticks(range(len(type_gen.index)), type_gen.index)
    plt.title("Primary Type Count by Generation")
    plt.xlabel("Primary Type")
    plt.ylabel("Generation")
    save_current_figure("03_type_by_generation_heatmap.png")


def plot_missing_values(train):
    missing_rate = train.isna().mean().sort_values(ascending=False)
    missing_rate = missing_rate[missing_rate > 0].head(25)

    plt.figure(figsize=(12, 7))
    missing_rate.sort_values().plot(kind="barh")
    plt.title("Missing Value Rate by Column (Top 25)")
    plt.xlabel("Missing Rate")
    plt.ylabel("Column")
    save_current_figure("04_missing_values.png")


def plot_numeric_distributions(train):
    numeric_columns = [col for col in STAT_COLUMNS + PROFILE_COLUMNS + TYPE_SCORE_COLUMNS if col in train.columns]
    n_cols = 3
    n_rows = (len(numeric_columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, numeric_columns):
        values = train[col].dropna().astype(float)
        ax.hist(values, bins=30)
        ax.set_title(f"{col} Distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for ax in axes[len(numeric_columns):]:
        ax.axis("off")

    save_current_figure("05_numeric_distributions.png")


def plot_stat_boxplots_by_type(train):
    stat_data = train.melt(
        id_vars=TARGET_COLUMN,
        value_vars=[col for col in STAT_COLUMNS if col in train.columns],
        var_name="stat",
        value_name="value",
    )

    plt.figure(figsize=(16, 8))
    if sns is not None:
        sns.boxplot(data=stat_data, x=TARGET_COLUMN, y="value", hue="stat")
    else:
        stat_data.boxplot(column="value", by=[TARGET_COLUMN, "stat"], rot=90)
    plt.title("Battle Stat Distribution by Primary Type")
    plt.xlabel("Primary Type")
    plt.ylabel("Stat Value")
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Stat", ncol=3)
    save_current_figure("06_stat_boxplots_by_type.png")


def plot_average_stats_radar_like(train):
    avg_stats = train.groupby(TARGET_COLUMN)[STAT_COLUMNS].mean().astype(float)

    plt.figure(figsize=(12, 7))
    if sns is not None:
        sns.heatmap(avg_stats, annot=True, fmt=".1f", cmap="coolwarm", linewidths=0.5)
    else:
        plt.imshow(avg_stats, aspect="auto", cmap="coolwarm")
        plt.colorbar(label="Average Stat")
        plt.xticks(range(len(avg_stats.columns)), avg_stats.columns, rotation=45, ha="right")
        plt.yticks(range(len(avg_stats.index)), avg_stats.index)
    plt.title("Average Battle Stats by Primary Type")
    plt.xlabel("Stat")
    plt.ylabel("Primary Type")
    save_current_figure("07_average_stats_by_type.png")


def plot_correlation_heatmap(train):
    readable_columns = STAT_COLUMNS + [
        "height_m",
        "weight_kg",
        "capture_rate",
        "base_egg_steps",
        "stat_total_calc",
        "attack_gap",
        "stat_range",
        "weight_height_ratio",
        "has_secondary_type",
        "is_legendary_or_mythical",
    ] + TYPE_SCORE_COLUMNS
    numeric_columns = [col for col in readable_columns if col in train.columns]
    corr = train[numeric_columns].astype(float).corr()
    corr = corr.rename(index=TYPE_SCORE_LABELS, columns=TYPE_SCORE_LABELS)

    plt.figure(figsize=(13, 11))
    if sns is not None:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=0.5)
    else:
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Core Numeric Feature Correlation")
    save_current_figure("08_correlation_heatmap.png")


def plot_primary_type_numeric_association(train):
    numeric_columns = [
        col
        for col in EDA_NUMERIC_COLUMNS + DERIVED_EDA_NUMERIC_COLUMNS
        if col in train.columns
    ]
    association = compute_eta_squared_by_target(train, numeric_columns, TARGET_COLUMN).head(20)

    plt.figure(figsize=(12, 8))
    association.set_index("feature")["eta_squared"].sort_values().plot(kind="barh")
    plt.title("Numeric Feature Association with Primary Type (Eta Squared)")
    plt.xlabel("Eta Squared")
    plt.ylabel("Feature")
    save_current_figure("09_primary_type_numeric_association.png")


def plot_primary_type_categorical_association(train):
    association = compute_categorical_target_association(train, TARGET_COLUMN).head(20)
    if association.empty:
        return

    plt.figure(figsize=(12, 7))
    association.set_index("feature")["cramers_v"].sort_values().plot(kind="barh")
    plt.title("Categorical Feature Association with Primary Type (Cramer's V)")
    plt.xlabel("Cramer's V")
    plt.ylabel("Feature")
    save_current_figure("10_primary_type_categorical_association.png")


def plot_height_weight_scatter(train):
    plt.figure(figsize=(10, 7))
    plot_data = train.dropna(subset=["height_m", "weight_kg", TARGET_COLUMN])
    if sns is not None:
        sns.scatterplot(
            data=plot_data,
            x="height_m",
            y="weight_kg",
            hue=TARGET_COLUMN,
            alpha=0.75,
        )
    else:
        for label, group in plot_data.groupby(TARGET_COLUMN):
            plt.scatter(group["height_m"], group["weight_kg"], label=label, alpha=0.75)
    plt.title("Height vs Weight by Primary Type")
    plt.xlabel("Height (m)")
    plt.ylabel("Weight (kg)")
    plt.legend(title="Primary Type", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_figure("11_height_weight_scatter.png")


def plot_capture_rate_by_type(train):
    plt.figure(figsize=(13, 6))
    plot_data = train.dropna(subset=["capture_rate", TARGET_COLUMN]).copy()
    plot_data["capture_rate"] = plot_data["capture_rate"].astype(float)
    order = plot_data.groupby(TARGET_COLUMN)["capture_rate"].median().sort_values().index
    if sns is not None:
        sns.boxplot(data=plot_data, x=TARGET_COLUMN, y="capture_rate", order=order)
    else:
        plot_data.boxplot(column="capture_rate", by=TARGET_COLUMN, rot=45)
    plt.title("Capture Rate by Primary Type")
    plt.xlabel("Primary Type")
    plt.ylabel("Capture Rate")
    plt.xticks(rotation=45, ha="right")
    save_current_figure("12_capture_rate_by_type.png")


def plot_legendary_flags(train):
    flag_counts = train[FLAG_COLUMNS].astype(float).sum().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    flag_counts.plot(kind="bar")
    plt.title("Legendary/Sublegendary/Mythical Counts")
    plt.xlabel("Flag")
    plt.ylabel("Count")
    plt.xticks(rotation=20, ha="right")
    save_current_figure("13_legendary_flags.png")


def plot_top_abilities(train):
    ability_columns = [col for col in train.columns if col.startswith("abilities_")]
    ability_counts = (
        train[ability_columns]
        .stack()
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .value_counts()
        .head(20)
    )

    plt.figure(figsize=(11, 7))
    ability_counts.sort_values().plot(kind="barh")
    plt.title("Top 20 Abilities")
    plt.xlabel("Count")
    plt.ylabel("Ability")
    save_current_figure("14_top_abilities.png")


def plot_description_word_frequency(train):
    description_columns = [col for col in train.columns if "description" in col]
    text = " ".join(
        train[description_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .tolist()
    ).lower()
    words = re.findall(r"[a-z]{3,}", text)
    word_counts = pd.Series([word for word in words if word not in DESCRIPTION_STOP_WORDS]).value_counts().head(25)

    plt.figure(figsize=(11, 8))
    word_counts.sort_values().plot(kind="barh")
    plt.title("Top Words in Pokemon Descriptions")
    plt.xlabel("Count")
    plt.ylabel("Word")
    save_current_figure("15_description_word_frequency.png")


def plot_description_tokens_by_primary_type(train):
    association = compute_description_type_association(train, min_doc_count=3, top_n_per_type=1)
    if association.empty:
        return

    association = association.sort_values("chi_square", ascending=False).head(30)
    labels = association["primary_type"] + ": " + association["token"]

    plt.figure(figsize=(12, 9))
    plt.barh(labels[::-1], association["chi_square"].iloc[::-1])
    plt.title("Most Type-Decisive Description Tokens")
    plt.xlabel("Chi-square Association with Primary Type")
    plt.ylabel("Primary Type: Token")
    save_current_figure("16_description_type_decisive_tokens.png")


def plot_description_token_type_heatmap(train):
    association = compute_description_type_association(train, min_doc_count=3, top_n_per_type=3)
    if association.empty:
        return

    top_tokens = association.sort_values("chi_square", ascending=False)["token"].drop_duplicates().head(25)
    token_presence = build_description_token_presence(train)
    token_type_counts = pd.crosstab(token_presence["token"], token_presence[TARGET_COLUMN])
    token_type_counts = token_type_counts.reindex(index=top_tokens).fillna(0)
    type_counts = train[TARGET_COLUMN].value_counts()
    token_type_rates = token_type_counts.div(type_counts, axis=1).fillna(0)
    token_type_rates = token_type_rates[
        [type_name for type_name in POKEMON_TYPES if type_name in token_type_rates.columns]
    ]

    plt.figure(figsize=(14, 10))
    if sns is not None:
        sns.heatmap(token_type_rates, cmap="viridis", linewidths=0.3)
    else:
        plt.imshow(token_type_rates, aspect="auto", cmap="viridis")
        plt.colorbar(label="Token Document Rate")
        plt.xticks(range(len(token_type_rates.columns)), token_type_rates.columns, rotation=45, ha="right")
        plt.yticks(range(len(token_type_rates.index)), token_type_rates.index)
    plt.title("Description Token Rate by Primary Type")
    plt.xlabel("Primary Type")
    plt.ylabel("Description Token")
    save_current_figure("17_description_token_type_heatmap.png")


def plot_secondary_type_rate_by_primary(train):
    secondary_rate = (
        train.groupby(TARGET_COLUMN)["has_secondary_type"]
        .mean()
        .sort_values(ascending=True)
    )

    plt.figure(figsize=(12, 7))
    secondary_rate.plot(kind="barh")
    plt.title("Secondary Type Rate by Primary Type")
    plt.xlabel("Share with Secondary Type")
    plt.ylabel("Primary Type")
    save_current_figure("18_secondary_type_rate_by_primary.png")


def plot_type_pair_heatmap(train):
    type_pairs = pd.crosstab(train[TARGET_COLUMN], train["secondary_type_clean"])
    row_order = [type_name for type_name in POKEMON_TYPES if type_name in type_pairs.index]
    column_order = ["no_secondary"] + [
        type_name for type_name in POKEMON_TYPES if type_name in type_pairs.columns
    ]
    type_pairs = type_pairs.reindex(index=row_order, columns=column_order, fill_value=0)

    plt.figure(figsize=(15, 10))
    if sns is not None:
        sns.heatmap(type_pairs, cmap="mako", linewidths=0.3)
    else:
        plt.imshow(type_pairs, aspect="auto", cmap="mako")
        plt.colorbar(label="Count")
        plt.xticks(range(len(type_pairs.columns)), type_pairs.columns, rotation=45, ha="right")
        plt.yticks(range(len(type_pairs.index)), type_pairs.index)
    plt.title("Primary and Secondary Type Pair Counts")
    plt.xlabel("Secondary Type")
    plt.ylabel("Primary Type")
    save_current_figure("19_primary_secondary_type_pairs.png")


def plot_stat_archetype_by_type(train):
    archetype_columns = [
        "stat_total_calc",
        "offense_total",
        "defense_total",
        "physical_bulk",
        "special_bulk",
        "attack_gap",
        "speed",
        "capture_rate",
    ]
    available_columns = [col for col in archetype_columns if col in train.columns]
    archetypes = train.groupby(TARGET_COLUMN)[available_columns].mean().astype(float)
    archetypes = archetypes.reindex([type_name for type_name in POKEMON_TYPES if type_name in archetypes.index])
    z_scored = (archetypes - archetypes.mean()) / archetypes.std(ddof=0).replace(0, np.nan)

    plt.figure(figsize=(12, 9))
    if sns is not None:
        sns.heatmap(z_scored, cmap="vlag", center=0, linewidths=0.5)
    else:
        plt.imshow(z_scored, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
        plt.colorbar(label="Type-level z-score")
        plt.xticks(range(len(z_scored.columns)), z_scored.columns, rotation=45, ha="right")
        plt.yticks(range(len(z_scored.index)), z_scored.index)
    plt.title("Type Archetypes from Battle Stats and Capture Rate")
    plt.xlabel("Feature")
    plt.ylabel("Primary Type")
    save_current_figure("20_type_stat_archetypes.png")


def plot_total_stats_vs_capture_rate(train):
    plot_data = train.dropna(subset=["stat_total_calc", "capture_rate", TARGET_COLUMN]).copy()
    plot_data["capture_rate"] = plot_data["capture_rate"].astype(float)
    plot_data["stat_total_calc"] = plot_data["stat_total_calc"].astype(float)

    plt.figure(figsize=(11, 7))
    if sns is not None:
        sns.scatterplot(
            data=plot_data,
            x="stat_total_calc",
            y="capture_rate",
            hue=TARGET_COLUMN,
            style="legendary_status",
            alpha=0.8,
        )
    else:
        for label, group in plot_data.groupby(TARGET_COLUMN):
            plt.scatter(group["stat_total_calc"], group["capture_rate"], label=label, alpha=0.8)
    plt.title("Stat Total vs Capture Rate by Primary Type")
    plt.xlabel("Calculated Base Stat Total")
    plt.ylabel("Capture Rate")
    plt.legend(title="Type / Status", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_figure("21_stat_total_vs_capture_rate.png")


def plot_legendary_rate_by_generation(train):
    generation_summary = train.groupby("gen").agg(
        count=(TARGET_COLUMN, "size"),
        legendary_or_mythical_rate=("is_legendary_or_mythical", "mean"),
    )
    generation_summary = generation_summary.reindex(
        sorted(generation_summary.index, key=lambda value: GENERATION_MAP.get(str(value), 99))
    )

    plt.figure(figsize=(10, 5))
    ax = generation_summary["legendary_or_mythical_rate"].plot(kind="bar")
    ax.set_title("Legendary or Mythical Rate by Generation")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Rate")
    save_current_figure("22_legendary_rate_by_generation.png")


def plot_type_effectiveness_by_primary(train):
    available_columns = [col for col in TYPE_SCORE_COLUMNS if col in train.columns]
    if not available_columns:
        return

    type_effectiveness = train.groupby(TARGET_COLUMN)[available_columns].mean().astype(float)
    type_effectiveness = type_effectiveness.reindex(
        [type_name for type_name in POKEMON_TYPES if type_name in type_effectiveness.index]
    )

    plt.figure(figsize=(10, 9))
    if sns is not None:
        sns.heatmap(type_effectiveness, annot=True, fmt=".1f", cmap="rocket_r", linewidths=0.5)
    else:
        plt.imshow(type_effectiveness, aspect="auto", cmap="rocket_r")
        plt.colorbar(label="Average Score")
        plt.xticks(range(len(type_effectiveness.columns)), type_effectiveness.columns, rotation=45, ha="right")
        plt.yticks(range(len(type_effectiveness.index)), type_effectiveness.index)
    plt.title("Type Effectiveness Score Averages by Primary Type")
    plt.xlabel("Effectiveness Score Group")
    plt.ylabel("Primary Type")
    save_current_figure("23_type_effectiveness_by_primary.png")


def plot_evolution_methods_by_type(train):
    evolution_columns = [
        "has_trade_evolution",
        "has_level_evolution",
        "has_stone_or_item_evolution",
        "has_friendship_evolution",
    ]
    evolution_summary = train.groupby(TARGET_COLUMN)[evolution_columns].mean()
    evolution_summary = evolution_summary.reindex(
        [type_name for type_name in POKEMON_TYPES if type_name in evolution_summary.index]
    )

    plt.figure(figsize=(10, 9))
    if sns is not None:
        sns.heatmap(evolution_summary, annot=True, fmt=".2f", cmap="crest", linewidths=0.5)
    else:
        plt.imshow(evolution_summary, aspect="auto", cmap="Greens")
        plt.colorbar(label="Rate")
        plt.xticks(range(len(evolution_summary.columns)), evolution_summary.columns, rotation=45, ha="right")
        plt.yticks(range(len(evolution_summary.index)), evolution_summary.index)
    plt.title("Evolution Method Signals by Primary Type")
    plt.xlabel("Evolution Signal")
    plt.ylabel("Primary Type")
    save_current_figure("24_evolution_methods_by_type.png")


def compare_train_test_numeric_distribution(train, test):
    common_columns = [col for col in STAT_COLUMNS + PROFILE_COLUMNS if col in train.columns and col in test.columns]
    n_cols = 3
    n_rows = (len(common_columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, common_columns):
        ax.hist(train[col].dropna().astype(float), bins=25, alpha=0.6, label="train")
        ax.hist(test[col].dropna().astype(float), bins=25, alpha=0.6, label="test")
        ax.set_title(f"Train/Test {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend()

    for ax in axes[len(common_columns):]:
        ax.axis("off")

    save_current_figure("25_train_test_numeric_comparison.png")


def plot_engineered_numeric_feature_significance(train):
    significance_data = add_oof_lookup_features(train)
    numeric_significance = compute_numeric_engineered_significance(significance_data).head(25)
    if numeric_significance.empty:
        return

    plt.figure(figsize=(12, 9))
    numeric_significance.set_index("feature")["eta_squared"].sort_values().plot(kind="barh")
    plt.title("Engineered Numeric Feature Significance vs Primary Type")
    plt.xlabel("Eta Squared")
    plt.ylabel("Engineered Feature")
    save_current_figure("26_engineered_numeric_feature_significance.png")


def plot_engineered_categorical_feature_significance(train):
    significance_data = add_oof_lookup_features(train)
    categorical_significance = compute_categorical_engineered_significance(significance_data)
    if categorical_significance.empty:
        return

    plt.figure(figsize=(12, 6))
    categorical_significance.set_index("feature")["cramers_v"].sort_values().plot(kind="barh")
    plt.title("Engineered Categorical Feature Significance vs Primary Type")
    plt.xlabel("Cramer's V")
    plt.ylabel("Engineered Feature")
    save_current_figure("27_engineered_categorical_feature_significance.png")


def plot_engineered_feature_significance_overview(train):
    _, numeric_significance, categorical_significance, overview = export_engineered_feature_significance(train)
    if overview.empty:
        return

    plot_data = overview.head(30).copy()
    colors = np.where(plot_data["feature_kind"].eq("numeric_engineered"), "#4C72B0", "#55A868")
    plt.figure(figsize=(12, 10))
    plt.barh(plot_data["feature"].iloc[::-1], plot_data["association_score"].iloc[::-1], color=colors[::-1])
    plt.title("Top Engineered Feature Signals")
    plt.xlabel("Association Score (Eta Squared or Cramer's V)")
    plt.ylabel("Engineered Feature")
    save_current_figure("28_engineered_feature_significance_overview.png")


def run_eda():
    setup_plot_style()
    train, test = load_data()

    print_basic_summary(train, test)
    export_numeric_eda(train, test)
    plot_target_distribution(train)
    plot_generation_distribution(train)
    plot_type_by_generation(train)
    plot_missing_values(train)
    plot_numeric_distributions(train)
    plot_stat_boxplots_by_type(train)
    plot_average_stats_radar_like(train)
    plot_correlation_heatmap(train)
    plot_primary_type_numeric_association(train)
    plot_primary_type_categorical_association(train)
    plot_height_weight_scatter(train)
    plot_capture_rate_by_type(train)
    plot_legendary_flags(train)
    plot_top_abilities(train)
    plot_description_word_frequency(train)
    plot_description_tokens_by_primary_type(train)
    plot_description_token_type_heatmap(train)
    plot_secondary_type_rate_by_primary(train)
    plot_type_pair_heatmap(train)
    plot_stat_archetype_by_type(train)
    plot_total_stats_vs_capture_rate(train)
    plot_legendary_rate_by_generation(train)
    plot_type_effectiveness_by_primary(train)
    plot_evolution_methods_by_type(train)
    compare_train_test_numeric_distribution(train, test)
    plot_engineered_numeric_feature_significance(train)
    plot_engineered_categorical_feature_significance(train)
    plot_engineered_feature_significance_overview(train)

    print(f"\nEDA plots and numeric summaries saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run_eda()
