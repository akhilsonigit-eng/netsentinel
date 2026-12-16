
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from backend.ingestion.unsw_loader import load_unsw_dataset


# Configure visualization style
sns.set_theme(style="whitegrid")


def inspect_features(df):
    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset shape:", df.shape)

    print("\n========== COLUMN CLASSIFICATION ==========")

    for column in df.columns:

        if column == "id":
            category = "Identifier"

        elif column in ["label", "attack_cat"]:
            category = "Target"

        elif pd.api.types.is_numeric_dtype(df[column]):
            category = "Numerical"

        else:
            category = "Categorical"

        print(f"{column:25} | {category}")

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== UNIQUE VALUES ==========")

    for column in df.columns:
        print(f"{column:25} | {df[column].nunique()} unique values")


def target_analysis(df):

    print("\n========== TARGET ANALYSIS ==========")

    print("\nBinary target distribution:")
    print(df["label"].value_counts())

    print("\nAttack category distribution:")
    print(df["attack_cat"].value_counts(dropna=False))


def plot_feature_types(df):

    numerical_count = len(
        df.select_dtypes(include="number").columns
    )

    categorical_count = len(
        df.select_dtypes(exclude="number").columns
    )

    feature_types = pd.Series({
        "Numerical": numerical_count,
        "Categorical": categorical_count
    })

    plt.figure(figsize=(7, 5))

    sns.barplot(
        x=feature_types.index,
        y=feature_types.values
    )

    plt.title("Numerical vs Categorical Features")
    plt.xlabel("Feature Type")
    plt.ylabel("Number of Columns")

    plt.tight_layout()
    plt.show()


def plot_target_distribution(df):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="label"
    )

    plt.title("Normal vs Attack Distribution")
    plt.xlabel("Label (0 = Normal, 1 = Attack)")
    plt.ylabel("Number of Records")

    plt.tight_layout()
    plt.show()


def plot_attack_categories(df):

    category_order = df["attack_cat"].value_counts().index

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        y="attack_cat",
        order=category_order
    )

    plt.title("Attack Category Distribution")
    plt.xlabel("Number of Records")
    plt.ylabel("Attack Category")

    plt.tight_layout()
    plt.show()


def plot_unique_values(df):

    # Exclude identifier and target columns
    feature_df = df.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    unique_counts = (
        feature_df.nunique()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 9))

    sns.barplot(
        x=unique_counts.values,
        y=unique_counts.index
    )

    plt.title("Unique Values per Input Feature")
    plt.xlabel("Number of Unique Values")
    plt.ylabel("Feature")

    plt.tight_layout()
    plt.show()


def plot_feature_analysis(df):

    print("\n========== GENERATING FEATURE PLOTS ==========")

    plot_feature_types(df)

    plot_target_distribution(df)

    plot_attack_categories(df)

    plot_unique_values(df)

    print("\nAll feature analysis plots generated successfully!")


if __name__ == "__main__":

    # Load datasets
    train_df, test_df = load_unsw_dataset()

    # Training dataset analysis
    print("\n========== TRAINING DATASET ANALYSIS ==========")

    inspect_features(train_df)

    target_analysis(train_df)

    plot_feature_analysis(train_df)
