
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from backend.ingestion.unsw_loader import load_unsw_dataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

# Test multiple anomaly score thresholds.
THRESHOLDS = [
    -0.10,
    -0.05,
    0.00,
    0.02,
    0.05,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20
]

BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSOR_PATH = (
    BASE_DIR
    / "artifacts"
    / "preprocessed"
    / "preprocessor_all_features.joblib"
)

MODEL_PATH = (
    BASE_DIR
    / "artifacts"
    / "models"
    / "isolation_forest.joblib"
)

OUTPUT_DIR = (
    BASE_DIR
    / "artifacts"
    / "isolation_forest_threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD VALIDATION DATA
# ==========================================

def load_validation_data():

    print("\nLoading UNSW-NB15 dataset...")

    train_df, _ = load_unsw_dataset()

    X = train_df.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    y = train_df["label"]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Validation records:", X_valid.shape[0])

    return X_valid, y_valid


# ==========================================
# 3. LOAD MODEL AND PREPROCESSOR
# ==========================================

def load_artifacts():

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Isolation Forest model not found: {MODEL_PATH}"
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    print("\nPreprocessor loaded successfully.")
    print("Isolation Forest model loaded successfully.")

    return preprocessor, model


# ==========================================
# 4. CALCULATE ANOMALY SCORES
# ==========================================

def calculate_anomaly_scores(model, X_valid_processed):

    # Higher score = more anomalous.
    scores = -model.decision_function(
        X_valid_processed
    )

    return scores


# ==========================================
# 5. EVALUATE THRESHOLDS
# ==========================================

def evaluate_thresholds(y_true, anomaly_scores):

    results = []

    print("\n========== THRESHOLD ANALYSIS ==========")

    for threshold in THRESHOLDS:

        # Score >= threshold means anomaly.
        y_pred = (
            anomaly_scores >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        false_positive_rate = (
            fp / (fp + tn)
            if (fp + tn) > 0 else 0
        )

        results.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "false_positive_rate": float(false_positive_rate),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        })

        print(
            f"\nThreshold: {threshold:.3f}"
        )

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print(
            "False Positive Rate:",
            round(false_positive_rate, 4)
        )

    return pd.DataFrame(results)


# ==========================================
# 6. SAVE RESULTS
# ==========================================

def save_results(results, y_true, anomaly_scores):

    results = results.sort_values(
        by="threshold"
    )

    results.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    # Best threshold according to validation F1.
    best_f1_row = results.loc[
        results["f1_score"].idxmax()
    ]

    summary = {
        "model": "Isolation Forest",
        "validation_records": int(len(y_true)),
        "threshold_selection_metric": "F1 Score",
        "best_threshold": float(best_f1_row["threshold"]),
        "best_f1_score": float(best_f1_row["f1_score"]),
        "best_precision": float(best_f1_row["precision"]),
        "best_recall": float(best_f1_row["recall"]),
        "best_false_positive_rate": float(
            best_f1_row["false_positive_rate"]
        )
    }

    with open(
        OUTPUT_DIR / "threshold_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    predictions_df = pd.DataFrame({
        "actual_label": np.asarray(y_true),
        "anomaly_score": anomaly_scores
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "validation_anomaly_scores.csv",
        index=False
    )

    print("\n========== BEST VALIDATION THRESHOLD ==========")

    print(
        "Best threshold:",
        summary["best_threshold"]
    )

    print(
        "Best F1:",
        round(summary["best_f1_score"], 4)
    )

    print(
        "Precision:",
        round(summary["best_precision"], 4)
    )

    print(
        "Recall:",
        round(summary["best_recall"], 4)
    )

    print(
        "False Positive Rate:",
        round(summary["best_false_positive_rate"], 4)
    )

    print("\nResults saved at:")
    print(OUTPUT_DIR)


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("\n========== ISOLATION FOREST THRESHOLD ANALYSIS ==========")

    X_valid, y_valid = load_validation_data()

    preprocessor, model = load_artifacts()

    print("\nTransforming validation data...")

    X_valid_processed = preprocessor.transform(
        X_valid
    )

    print(
        "Processed validation shape:",
        X_valid_processed.shape
    )

    anomaly_scores = calculate_anomaly_scores(
        model,
        X_valid_processed
    )

    results = evaluate_thresholds(
        y_valid.to_numpy(),
        anomaly_scores
    )

    save_results(
        results,
        y_valid.to_numpy(),
        anomaly_scores
    )

    print("\nThreshold analysis completed successfully!")


if __name__ == "__main__":

    main()
