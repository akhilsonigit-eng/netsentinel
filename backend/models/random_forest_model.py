
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from backend.processing.final_preprocessing import (
    preprocess_datasets
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_STATE = 42

N_ESTIMATORS = 100
MAX_DEPTH = 15
MIN_SAMPLES_LEAF = 2

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "artifacts" / "models"
REPORT_DIR = BASE_DIR / "artifacts" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

def create_random_forest():

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return model


# ==========================================
# 3. TRAIN MODEL
# ==========================================

def train_model(X_train, y_train, model_name):

    print(f"\n========== TRAINING {model_name} ==========")

    model = create_random_forest()

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print("Model training completed!")
    print(f"Training time: {training_time:.2f} seconds")

    return model, training_time


# ==========================================
# 4. EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_valid, y_valid, model_name):

    print(f"\n========== EVALUATION: {model_name} ==========")

    y_pred = model.predict(X_valid)

    y_probability = model.predict_proba(X_valid)[:, 1]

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

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")

    report = classification_report(
        y_valid,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0
    )

    print(report)

    # Save classification report
    report_file = REPORT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_classification_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_valid, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"]
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / (
            model_name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        )
    )

    plt.close()

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    }


# ==========================================
# 5. SAVE MODEL
# ==========================================

def save_model(model, model_name):

    model_path = MODEL_DIR / (
        model_name.lower().replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(model, model_path)

    print(f"\nModel saved: {model_path}")

    return model_path


# ==========================================
# 6. RUN BOTH EXPERIMENTS
# ==========================================

def run_experiments():

    print("\n========== NETSENTINEL RANDOM FOREST ==========")

    # Get preprocessed datasets
    datasets = preprocess_datasets()

    experiments = [
        {
            "name": "Random Forest All Features",
            "X_train": datasets["X_train"],
            "X_valid": datasets["X_valid"],
        },
        {
            "name": "Random Forest Top 30",
            "X_train": datasets["X_train_top30"],
            "X_valid": datasets["X_valid_top30"],
        }
    ]

    y_train = datasets["y_train"]
    y_valid = datasets["y_valid"]

    results = []

    for experiment in experiments:

        name = experiment["name"]

        # Train
        model, training_time = train_model(
            experiment["X_train"],
            y_train,
            name
        )

        # Evaluate
        metrics = evaluate_model(
            model,
            experiment["X_valid"],
            y_valid,
            name
        )

        metrics["Feature Count"] = experiment["X_train"].shape[1]
        metrics["Training Time (seconds)"] = training_time

        results.append(metrics)

        # Save model
        save_model(model, name)

    # Save comparison results
    results_df = pd.DataFrame(results)

    results_path = REPORT_DIR / "random_forest_comparison.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")

    print(results_df.to_string(index=False))

    # Save experiment metadata
    metadata = {
        "algorithm": "RandomForestClassifier",
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "validation_metrics": results
    }

    with open(
        REPORT_DIR / "random_forest_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    # F1 comparison chart
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="F1 Score"
    )

    plt.title("Random Forest - F1 Score Comparison")
    plt.ylim(0, 1)
    plt.xticks(rotation=10)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "random_forest_f1_comparison.png"
    )

    plt.show()

    print("\n========== TRAINING COMPLETED ==========")
    print("\nModels saved in:", MODEL_DIR)
    print("Reports saved in:", REPORT_DIR)


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    run_experiments()
