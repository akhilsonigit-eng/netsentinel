
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from backend.ingestion.unsw_loader import load_unsw_dataset


# Features selected for advanced analysis
SELECTED_FEATURES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate"
]


def numerical_analysis(df):
    print("\n--- Numerical Feature Statistics ---")

    print(df[SELECTED_FEATURES].describe().T)

    for feature in SELECTED_FEATURES:
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=feature, bins=50, kde=True)
        plt.title(f"Distribution of {feature}")
        plt.tight_layout()
        plt.show()


def correlation_analysis(df):
    print("\n--- Feature Correlation ---")

    numeric_features = df.select_dtypes(include="number").drop(
        columns=["id", "label"],
        errors="ignore"
    )

    correlation = numeric_features.corr()

    plt.figure(figsize=(16, 12))
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        linewidths=0.2
    )
    plt.title("Numerical Feature Correlation")
    plt.tight_layout()
    plt.show()


def outlier_analysis(df):
    print("\n--- IQR Outlier Analysis ---")

    for feature in SELECTED_FEATURES:
        q1 = df[feature].quantile(0.25)
        q3 = df[feature].quantile(0.75)

        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[feature] < lower_bound) |
            (df[feature] > upper_bound)
        ]

        print(f"\nFeature: {feature}")
        print("Outliers:", len(outliers))
        print("Outlier percentage:", round(
            len(outliers) / len(df) * 100, 2
        ), "%")


def feature_vs_target_analysis(df):
    print("\n--- Feature Comparison: Normal vs Attack ---")

    for feature in SELECTED_FEATURES:
        print(f"\n{feature} by label:")
        print(df.groupby("label")[feature].agg(
            ["mean", "median", "min", "max"]
        ))

        plt.figure(figsize=(7, 4))
        sns.boxplot(data=df, x="label", y=feature)
        plt.title(f"{feature}: Normal vs Attack")
        plt.xlabel("Label (0 = Normal, 1 = Attack)")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    train_df, test_df = load_unsw_dataset()

    # Advanced EDA is performed on training data.
    numerical_analysis(train_df)
    correlation_analysis(train_df)
    outlier_analysis(train_df)
    feature_vs_target_analysis(train_df)
