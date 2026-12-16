
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from backend.ingestion.unsw_loader import load_unsw_dataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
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

FEATURE_SELECTION_SIZES = [10, 20, 30]

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "artifacts" / "feature_selection_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. PREPARE DATA
# ==========================================

def prepare_data(df):

    print("\nPreparing dataset...")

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

    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y


# ==========================================
# 3. RANK FEATURES USING TRAINING DATA
# ==========================================

def rank_features(X_train, y_train):

    print("\n========== FEATURE RANKING ==========")

    # Identify categorical one-hot and binary columns
    discrete_features = np.array([
        (
            column in CATEGORICAL_FEATURES
            or any(
                column.startswith(category + "_")
                for category in CATEGORICAL_FEATURES
            )
            or X_train[column].nunique() <= 2
        )
        for column in X_train.columns
    ])

    # Mutual Information
    print("\nCalculating Mutual Information...")

    mi_scores = mutual_info_classif(
        X_train,
        y_train,
        discrete_features=discrete_features,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    mi_df = pd.DataFrame({
        "Feature": X_train.columns,
        "MI Score": mi_scores
    })

    mi_df["MI Rank"] = mi_df["MI Score"].rank(
        ascending=False,
        method="min"
    )

    # Random Forest importance
    print("Training Random Forest for feature ranking...")

    ranking_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    ranking_model.fit(X_train, y_train)

    rf_df = pd.DataFrame({
        "Feature": X_train.columns,
        "RF Importance": ranking_model.feature_importances_
    })

    rf_df["RF Rank"] = rf_df["RF Importance"].rank(
        ascending=False,
        method="min"
    )

    # Combine rankings
    ranking_df = mi_df.merge(
        rf_df,
        on="Feature"
    )

    ranking_df["Average Rank"] = ranking_df[
        ["MI Rank", "RF Rank"]
    ].mean(axis=1)

    ranking_df = ranking_df.sort_values(
        "Average Rank"
    ).reset_index(drop=True)

    ranking_df.to_csv(
        OUTPUT_DIR / "validation_feature_ranking.csv",
        index=False
    )

    print("\nTop 20 ranked features:")

    print(
        ranking_df.head(20).to_string(index=False)
    )

    return ranking_df


# ==========================================
# 4. EVALUATE FEATURE SUBSETS
# ==========================================

def evaluate_feature_subsets(
    X_train,
    X_valid,
    y_train,
    y_valid,
    ranking_df
):

    print("\n========== FEATURE SUBSET EVALUATION ==========")

    results = []

    feature_sets = {
        "All Features": list(X_train.columns)
    }

    ranked_features = ranking_df["Feature"].tolist()

    for count in FEATURE_SELECTION_SIZES:

        feature_sets[f"Top {count} Features"] = (
            ranked_features[:count]
        )

    for experiment, selected_features in feature_sets.items():

        print(f"\nRunning: {experiment}")

        start_time = time.perf_counter()

        # Select features
        X_train_selected = X_train[selected_features]
        X_valid_selected = X_valid[selected_features]

        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(
            X_train_selected,
            y_train
        )

        # Predictions
        y_pred = model.predict(X_valid_selected)

        y_probability = model.predict_proba(
            X_valid_selected
        )[:, 1]

        training_time = time.perf_counter() - start_time

        # Evaluation metrics
        accuracy = accuracy_score(y_valid, y_pred)

        precision = precision_score(
            y_valid,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_valid,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_valid,
            y_pred,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_valid,
            y_probability
        )

        results.append({
            "Experiment": experiment,
            "Feature Count": len(selected_features),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc,
            "Training Time (seconds)": training_time
        })

        print(f"Features: {len(selected_features)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Time: {training_time:.2f} seconds")

        # Save classification report
        report = classification_report(
            y_valid,
            y_pred,
            zero_division=0
        )

        report_path = OUTPUT_DIR / (
            experiment.lower().replace(" ", "_")
            + "_classification_report.txt"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

        # Save confusion matrix
        cm = confusion_matrix(y_valid, y_pred)

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues"
        )

        plt.title(f"Confusion Matrix - {experiment}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / (
                experiment.lower().replace(" ", "_")
                + "_confusion_matrix.png"
            )
        )

        plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "feature_selection_evaluation.csv",
        index=False
    )

    return results_df


# ==========================================
# 5. COMPARE EXPERIMENT RESULTS
# ==========================================

def compare_results(results_df):

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    # Compare F1 scores
    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="Experiment",
        y="F1 Score"
    )

    plt.title("F1 Score Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "f1_score_comparison.png"
    )

    plt.show()

    # Compare training time
    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="Experiment",
        y="Training Time (seconds)"
    )

    plt.title("Training Time Comparison")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_time_comparison.png"
    )

    plt.show()

    best_result = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    print("\nBest validation F1 result:")

    print(best_result.to_string())


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    # Load dataset
    train_df, test_df = load_unsw_dataset()

    print("\n========== FEATURE SELECTION EVALUATION ==========")

    # Prepare training data
    X, y = prepare_data(train_df)

    # Stratified training-validation split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining split:", X_train.shape)
    print("Validation split:", X_valid.shape)

    # Rank features using training split only
    ranking_df = rank_features(
        X_train,
        y_train
    )

    # Evaluate different feature subsets
    results_df = evaluate_feature_subsets(
        X_train,
        X_valid,
        y_train,
        y_valid,
        ranking_df
    )

    # Compare results
    compare_results(results_df)

    print("\n========== EVALUATION COMPLETED ==========")

    print("\nReports saved in:")
    print(OUTPUT_DIR)
