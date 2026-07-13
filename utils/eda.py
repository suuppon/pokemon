from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd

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
EDA_NUMERIC_COLUMNS = STAT_COLUMNS + PROFILE_COLUMNS + FLAG_COLUMNS + TYPE_SCORE_COLUMNS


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


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return clean_numeric_columns(train), clean_numeric_columns(test)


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


def export_numeric_eda(train, test):
    numeric_columns = [col for col in EDA_NUMERIC_COLUMNS if col in train.columns]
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
    if sns is not None:
        sns.countplot(data=train, x="gen", order=sorted(train["gen"].dropna().unique()))
    else:
        train["gen"].value_counts().sort_index().plot(kind="bar")
    plt.title("Pokemon Count by Generation")
    plt.xlabel("Generation")
    plt.ylabel("Count")
    save_current_figure("02_generation_distribution.png")


def plot_type_by_generation(train):
    type_gen = pd.crosstab(train["gen"], train[TARGET_COLUMN])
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
        if sns is not None:
            sns.histplot(values, kde=True, ax=ax)
        else:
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
    plt.legend(title="Stat", ncols=3)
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
    numeric_columns = [
        col
        for col in EDA_NUMERIC_COLUMNS
        if col in train.columns
    ]
    corr = train[numeric_columns].astype(float).corr()

    plt.figure(figsize=(12, 10))
    if sns is not None:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, linewidths=0.5)
    else:
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Numeric Feature Correlation")
    save_current_figure("08_correlation_heatmap.png")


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
    save_current_figure("09_height_weight_scatter.png")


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
    save_current_figure("10_capture_rate_by_type.png")


def plot_legendary_flags(train):
    flag_counts = train[FLAG_COLUMNS].sum().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    flag_counts.plot(kind="bar")
    plt.title("Legendary/Sublegendary/Mythical Counts")
    plt.xlabel("Flag")
    plt.ylabel("Count")
    plt.xticks(rotation=20, ha="right")
    save_current_figure("11_legendary_flags.png")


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
    save_current_figure("12_top_abilities.png")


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
    stop_words = {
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
        "when",
        "from",
        "will",
        "they",
        "their",
        "have",
        "has",
        "into",
    }
    word_counts = pd.Series([word for word in words if word not in stop_words]).value_counts().head(25)

    plt.figure(figsize=(11, 8))
    word_counts.sort_values().plot(kind="barh")
    plt.title("Top Words in Pokemon Descriptions")
    plt.xlabel("Count")
    plt.ylabel("Word")
    save_current_figure("13_description_word_frequency.png")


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

    save_current_figure("14_train_test_numeric_comparison.png")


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
    plot_height_weight_scatter(train)
    plot_capture_rate_by_type(train)
    plot_legendary_flags(train)
    plot_top_abilities(train)
    plot_description_word_frequency(train)
    compare_train_test_numeric_distribution(train, test)

    print(f"\nEDA plots and numeric summaries saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run_eda()
