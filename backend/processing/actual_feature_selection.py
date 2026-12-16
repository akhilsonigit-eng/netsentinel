
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


# ==========================================
# CONFIGURATION
# ==========================================

sns.set_theme(style="whitegrid")

TARGET_COLUMN = "label"

DROP_COLUMNS = [
    "id",
    "label",
    "attack_cat"
]

CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "artifacts" / "feature_selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. PREPARE DATA
# ==========================================

def prepare_data(df):

    print("\nPreparing features...")

    X = df.drop(
        columns=DROP_COLUMNS,
        errors="ignore"
    ).copy()

    y = df[TARGET_COLUMN].copy()

    X = pd.get_dummies(
        X,
        columns=CATEGORICAL_FEATURES,
        dtype=int
    )

    print("Input features:", X.shape)
    print("Target shape:", y.shape)

    return X, y


# ==========================================
# 2. CORRELATION ANALYSIS
# ==========================================

def correlation_analysis(X):

    print("\n========== CORRELATION ANALYSIS ==========")

    correlation_matrix = X.corr()

    plt.figure(figsize=(18, 14))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_matrix.png"
    )

    plt.show()

    # Find highly correlated feature pairs
    correlation_pairs = (
        correlation_matrix.abs()
        .where(
            np.triu(
                np.ones(correlation_matrix.shape),
                k=1
            ).astype(bool)
        )
        .stack()
        .reset_index()
    )

    correlation_pairs.columns = [
        "Feature 1",
        "Feature 2",
        "Correlation"
    ]

    correlation_pairs = correlation_pairs[
        correlation_pairs["Correlation"] >= 0.90
    ].sort_values(
        by="Correlation",
        ascending=False
    )

    print("\nHighly correlated feature pairs (>= 0.90):")

    print(
        correlation_pairs.head(30).to_string(index=False)
    )

    correlation_pairs.to_csv(
        OUTPUT_DIR / "high_correlation_pairs.csv",
        index=False
    )

    return correlation_matrix, correlation_pairs


# ==========================================
# 3. MUTUAL INFORMATION
# ==========================================

def mutual_information_analysis(X, y):

    print("\n========== MUTUAL INFORMATION ANALYSIS ==========")

    scores = mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Mutual Information": scores
    })

    importance_df = importance_df.sort_values(
        by="Mutual Information",
        ascending=False
    )

    print("\nTop 20 features:")

    print(
        importance_df.head(20).to_string(index=False)
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=importance_df.head(20),
        x="Mutual Information",
        y="Feature"
    )

    plt.title("Top 20 Features - Mutual Information")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "mutual_information.png"
    )

    plt.show()

    importance_df.to_csv(
        OUTPUT_DIR / "mutual_information_scores.csv",
        index=False
    )

    return importance_df


# ==========================================
# 4. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

def random_forest_analysis(X, y):

    print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Random Forest Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Random Forest Importance",
        ascending=False
    )

    print("\nTop 20 features:")

    print(
        importance_df.head(20).to_string(index=False)
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=importance_df.head(20),
        x="Random Forest Importance",
        y="Feature"
    )

    plt.title("Top 20 Features - Random Forest")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "random_forest_importance.png"
    )

    plt.show()

    importance_df.to_csv(
        OUTPUT_DIR / "random_forest_importance.csv",
        index=False
    )

    return model, X_valid, y_valid, importance_df


# ==========================================
# 5. PERMUTATION IMPORTANCE
# ==========================================

def permutation_importance_analysis(
    model,
    X_valid,
    y_valid
):

    print("\n========== PERMUTATION IMPORTANCE ==========")

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_valid,
        y_valid,
        n_repeats=3,
        random_state=RANDOM_STATE,
        scoring="f1",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_valid.columns,
        "Permutation Importance": result.importances_mean
    })

    importance_df = importance_df.sort_values(
        by="Permutation Importance",
        ascending=False
    )

    print("\nTop 20 features:")

    print(
        importance_df.head(20).to_string(index=False)
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=importance_df.head(20),
        x="Permutation Importance",
        y="Feature"
    )

    plt.title("Top 20 Features - Permutation Importance")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "permutation_importance.png"
    )

    plt.show()

    importance_df.to_csv(
        OUTPUT_DIR / "permutation_importance.csv",
        index=False
    )

    return importance_df


# ==========================================
# 6. FEATURE IMPORTANCE COMPARISON
# ==========================================

def compare_feature_importance(
    mutual_info_df,
    random_forest_df,
    permutation_df
):

    print("\n========== FEATURE IMPORTANCE COMPARISON ==========")

    comparison = mutual_info_df.merge(
        random_forest_df,
        on="Feature"
    ).merge(
        permutation_df,
        on="Feature"
    )

    comparison["MI Rank"] = (
        comparison["Mutual Information"]
        .rank(ascending=False, method="min")
    )

    comparison["RF Rank"] = (
        comparison["Random Forest Importance"]
        .rank(ascending=False, method="min")
    )

    comparison["Permutation Rank"] = (
        comparison["Permutation Importance"]
        .rank(ascending=False, method="min")
    )

    comparison["Average Rank"] = comparison[
        [
            "MI Rank",
            "RF Rank",
            "Permutation Rank"
        ]
    ].mean(axis=1)

    comparison = comparison.sort_values(
        by="Average Rank"
    )

    print("\nTop 20 overall features:")

    print(
        comparison.head(20).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "feature_importance_comparison.csv",
        index=False
    )

    return comparison


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    from backend.ingestion.unsw_loader import load_unsw_dataset

    # Load datasets
    train_df, test_df = load_unsw_dataset()

    print("\n========== FEATURE SELECTION STARTED ==========")

    # Use training dataset only for feature analysis
    X_train, y_train = prepare_data(train_df)

    # 1. Correlation analysis
    correlation_analysis(X_train)

    # 2. Mutual Information
    mutual_info_df = mutual_information_analysis(
        X_train,
        y_train
    )

    # 3. Random Forest
    (
        rf_model,
        X_valid,
        y_valid,
        rf_importance_df
    ) = random_forest_analysis(
        X_train,
        y_train
    )

    # 4. Permutation Importance
    permutation_df = permutation_importance_analysis(
        rf_model,
        X_valid,
        y_valid
    )

    # 5. Compare all methods
    comparison = compare_feature_importance(
        mutual_info_df,
        rf_importance_df,
        permutation_df
    )

    print("\n========== FEATURE SELECTION COMPLETED ==========")

    print("\nReports saved in:")
    print(OUTPUT_DIR)
