
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from backend.ingestion.unsw_loader import load_unsw_dataset
from backend.models.isolation_forest_model import NetworkAnomalyDetector


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
CONTAMINATION = 0.01

BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSOR_PATH = (
    BASE_DIR
    / "artifacts"
    / "preprocessed"
    / "preprocessor_all_features.joblib"
)

OUTPUT_DIR = (
    BASE_DIR
    / "artifacts"
    / "isolation_forest"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

def prepare_data():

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

    print("\nTraining records:", X_train.shape[0])
    print("Validation records:", X_valid.shape[0])

    return X_train, X_valid, y_train, y_valid


# ==========================================
# 3. LOAD EXISTING PREPROCESSOR
# ==========================================

def load_preprocessor():

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    print("\nExisting preprocessor loaded successfully.")

    return preprocessor


# ==========================================
# 4. TRAIN ON NORMAL TRAFFIC ONLY
# ==========================================

def train_detector():

    X_train, X_valid, y_train, y_valid = prepare_data()

    preprocessor = load_preprocessor()

    print("\nTransforming network traffic...")

    X_train_processed = preprocessor.transform(X_train)
    X_valid_processed = preprocessor.transform(X_valid)

    # Select only normal training records.
    normal_mask = (y_train.to_numpy() == 0)

    X_normal = X_train_processed[normal_mask]

    print("\n========== TRAINING DATA ==========")

    print("Total training records:", X_train.shape[0])
    print("Normal training records:", X_normal.shape[0])
    print("Attack records excluded:", int((y_train == 1).sum()))
    print("Processed features:", X_normal.shape[1])

    if X_normal.shape[0] == 0:
        raise ValueError(
            "No normal records available for training."
        )

    # Train Isolation Forest.
    detector = NetworkAnomalyDetector(
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE
    )

    detector.train(X_normal)

    # ======================================
    # 5. VALIDATION
    # ======================================

    print("\n========== VALIDATION ==========")

    y_pred = detector.predict(X_valid_processed)

    y_true = y_valid.to_numpy()

    # 0 = Normal
    # 1 = Attack / Anomaly

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) else 0
    )

    anomaly_detection_rate = (
        tp / (tp + fn) if (tp + fn) else 0
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0
        )
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("False Positive Rate:", round(false_positive_rate, 4))
    print("Anomaly Detection Rate:", round(anomaly_detection_rate, 4))

    # ======================================
    # 6. SAVE RESULTS
    # ======================================

    results = {
        "model": "Isolation Forest",
        "contamination": CONTAMINATION,
        "training_records": int(X_train.shape[0]),
        "normal_training_records": int(X_normal.shape[0]),
        "validation_records": int(X_valid.shape[0]),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "false_positive_rate": float(false_positive_rate),
        "anomaly_detection_rate": float(anomaly_detection_rate),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    with open(
        OUTPUT_DIR / "evaluation_results.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    predictions_df = pd.DataFrame({
        "actual_label": y_true,
        "anomaly_prediction": y_pred,
        "anomaly_score": detector.anomaly_scores(
            X_valid_processed
        )
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    print("\nEvaluation results saved.")
    print("Output directory:", OUTPUT_DIR)


# ==========================================
# 7. MAIN
# ==========================================

if __name__ == "__main__":

    train_detector()
