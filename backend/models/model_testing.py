
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from backend.processing.final_preprocessing import preprocess_datasets


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "artifacts" / "models"
REPORT_DIR = BASE_DIR / "artifacts" / "model_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

def load_models():

    all_features_path = (
        MODEL_DIR / "random_forest_all_features.joblib"
    )

    top30_path = (
        MODEL_DIR / "random_forest_top_30.joblib"
    )

    if not all_features_path.exists():
        raise FileNotFoundError(
            f"Model not found: {all_features_path}"
        )

    if not top30_path.exists():
        raise FileNotFoundError(
            f"Model not found: {top30_path}"
        )

    all_features_model = joblib.load(all_features_path)
    top30_model = joblib.load(top30_path)

    print("\nBoth Random Forest models loaded successfully!")

    return all_features_model, top30_model


# ==========================================
# 3. EVALUATE MODEL ON TEST DATA
# ==========================================

def evaluate_model(model, X_test, y_test, model_name):

    print(f"\n========== {model_name} ==========")

    # Prediction
    start_time = time.perf_counter()

    y_pred = model.predict(X_test)

    prediction_time = time.perf_counter() - start_time

    # Attack probability
    y_probability = model.predict_proba(X_test)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")

    print(f"Prediction time: {prediction_time:.4f} seconds")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    report_file = REPORT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_test_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"]
    )

    plt.title(f"Test Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    confusion_path = REPORT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_test_confusion_matrix.png"
    )

    plt.savefig(confusion_path, dpi=300)
    plt.close()

    # Return metrics
    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Prediction Time (seconds)": prediction_time,
        "Test Records": len(y_test),
        "Feature Count": X_test.shape[1]
    }


# ==========================================
# 4. RUN OFFICIAL TESTING
# ==========================================

def run_model_testing():

    print("\n========== NETSENTINEL MODEL TESTING ==========")

    # Load models
    all_features_model, top30_model = load_models()

    # Recreate preprocessing using the existing pipeline.
    # The preprocessing function fits only on training data
    # and transforms the official test data.
    print("\nPreparing official testing dataset...")

    datasets = preprocess_datasets()

    X_test = datasets["X_test"]
    X_test_top30 = datasets["X_test_top30"]
    y_test = datasets["y_test"]

    print("\nOfficial test dataset ready!")
    print("All features shape:", X_test.shape)
    print("Top 30 shape:", X_test_top30.shape)
    print("Target shape:", y_test.shape)

    # Check that model and data feature dimensions match
    if X_test.shape[1] != all_features_model.n_features_in_:
        raise ValueError(
            "All-features model dimension mismatch. "
            f"Model expects {all_features_model.n_features_in_}, "
            f"but test data has {X_test.shape[1]} features."
        )

    if X_test_top30.shape[1] != top30_model.n_features_in_:
        raise ValueError(
            "Top-30 model dimension mismatch. "
            f"Model expects {top30_model.n_features_in_}, "
            f"but test data has {X_test_top30.shape[1]} features."
        )

    # Evaluate both models
    results = []

    all_features_results = evaluate_model(
        all_features_model,
        X_test,
        y_test,
        "Random Forest All Features"
    )

    results.append(all_features_results)

    top30_results = evaluate_model(
        top30_model,
        X_test_top30,
        y_test,
        "Random Forest Top 30"
    )

    results.append(top30_results)

    # ======================================
    # 5. SAVE COMPARISON
    # ======================================

    results_df = pd.DataFrame(results)

    csv_path = REPORT_DIR / "random_forest_test_comparison.csv"

    results_df.to_csv(csv_path, index=False)

    print("\n========== OFFICIAL TEST COMPARISON ==========")

    print(results_df.to_string(index=False))

    # ======================================
    # 6. SAVE JSON RESULTS
    # ======================================

    json_path = REPORT_DIR / "random_forest_test_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4
        )

    # ======================================
    # 7. METRIC COMPARISON CHART
    # ======================================

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    plot_df = results_df.melt(
        id_vars="Model",
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score",
        hue="Model"
    )

    plt.title("Random Forest - Official Test Performance")
    plt.ylim(0, 1)
    plt.tight_layout()

    chart_path = REPORT_DIR / "random_forest_test_comparison.png"

    plt.savefig(chart_path, dpi=300)
    plt.close()

    print("\n========== TESTING COMPLETED ==========")

    print("\nResults saved:")
    print(csv_path)
    print(json_path)
    print(chart_path)

    print("\nModel evaluation completed successfully!")


# ==========================================
# 8. MAIN
# ==========================================

if __name__ == "__main__":

    run_model_testing()
