
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from backend.ingestion.unsw_loader import load_unsw_dataset


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSOR_PATH = (
    BASE_DIR / "artifacts" / "preprocessed"
    / "preprocessor_all_features.joblib"
)

MODEL_PATH = (
    BASE_DIR / "artifacts" / "models"
    / "isolation_forest.joblib"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts"
    / "isolation_forest_official_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [-0.10, -0.05, 0.00]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading UNSW-NB15 official test dataset...")

_, test_df = load_unsw_dataset()

y_test = test_df["label"].astype(int).to_numpy()

X_test = test_df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

print(f"Test records: {X_test.shape[0]}")
print(f"Raw features: {X_test.shape[1]}")


# --------------------------------------------------
# LOAD PREPROCESSOR AND MODEL
# --------------------------------------------------

print("\nLoading preprocessor and Isolation Forest model...")

preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

X_test_processed = preprocessor.transform(X_test)

print(f"Processed features: {X_test_processed.shape[1]}")


# --------------------------------------------------
# CALCULATE ANOMALY SCORES
# --------------------------------------------------

print("\nCalculating anomaly scores...")

anomaly_scores = -model.decision_function(
    X_test_processed
)


# --------------------------------------------------
# EVALUATE THRESHOLDS
# --------------------------------------------------

results = []
prediction_data = {
    "actual_label": y_test,
    "anomaly_score": anomaly_scores
}

for threshold in THRESHOLDS:

    predictions = (
        anomaly_scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": false_positive_rate,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    })

    prediction_data[
        f"prediction_{threshold:.2f}"
    ] = predictions

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"FPR:       {false_positive_rate:.4f}")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "threshold_comparison.csv",
    index=False
)

predictions_df = pd.DataFrame(prediction_data)

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

summary = {
    "model": "Isolation Forest",
    "dataset": "UNSW-NB15 Official Test Set",
    "test_records": int(X_test.shape[0]),
    "thresholds_evaluated": THRESHOLDS,
    "results": results
}

with open(
    OUTPUT_DIR / "evaluation_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 55)
print("OFFICIAL TEST EVALUATION COMPLETED")
print("=" * 55)

print(results_df.to_string(index=False))

print(f"\nResults saved in:\n{OUTPUT_DIR}")
