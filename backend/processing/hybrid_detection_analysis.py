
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
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSOR_PATH = (
    BASE_DIR / "artifacts" / "preprocessed"
    / "preprocessor_all_features.joblib"
)

RF_MODEL_PATH = (
    BASE_DIR / "artifacts" / "models"
    / "random_forest_all_features.joblib"
)

IF_MODEL_PATH = (
    BASE_DIR / "artifacts" / "models"
    / "isolation_forest.joblib"
)

OUTPUT_DIR = (
    BASE_DIR / "artifacts"
    / "hybrid_detection_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RF_THRESHOLD = 0.50

IF_THRESHOLDS = [-0.10, -0.05, 0.00]


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def evaluate_model(name, y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

print("\nLoading official UNSW-NB15 test dataset...")

_, test_df = load_unsw_dataset()

y_test = test_df["label"].astype(int).to_numpy()

X_test = test_df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

print(f"Test records: {X_test.shape[0]}")
print(f"Raw features: {X_test.shape[1]}")


# --------------------------------------------------
# LOAD MODELS AND PREPROCESSOR
# --------------------------------------------------

print("\nLoading models...")

preprocessor = joblib.load(PREPROCESSOR_PATH)
rf_model = joblib.load(RF_MODEL_PATH)
if_model = joblib.load(IF_MODEL_PATH)

X_processed = preprocessor.transform(X_test)

print(f"Processed features: {X_processed.shape[1]}")


# --------------------------------------------------
# RANDOM FOREST PREDICTIONS
# --------------------------------------------------

print("\nRunning Random Forest...")

rf_probabilities = rf_model.predict_proba(X_processed)

attack_class_index = np.where(
    rf_model.classes_ == 1
)[0][0]

rf_attack_probability = rf_probabilities[
    :, attack_class_index
]

rf_predictions = (
    rf_attack_probability >= RF_THRESHOLD
).astype(int)


# --------------------------------------------------
# ISOLATION FOREST ANOMALY SCORES
# --------------------------------------------------

print("Running Isolation Forest...")

if_scores = -if_model.decision_function(X_processed)


# --------------------------------------------------
# COMPARE INDIVIDUAL AND HYBRID MODELS
# --------------------------------------------------

results = []

prediction_data = {
    "actual_label": y_test,
    "rf_attack_probability": rf_attack_probability,
    "if_anomaly_score": if_scores,
    "rf_prediction": rf_predictions
}

# Random Forest baseline
results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)


for threshold in IF_THRESHOLDS:

    if_predictions = (
        if_scores >= threshold
    ).astype(int)

    # OR: either model detects an attack
    hybrid_or = np.logical_or(
        rf_predictions,
        if_predictions
    ).astype(int)

    # AND: both models must detect an attack
    hybrid_and = np.logical_and(
        rf_predictions,
        if_predictions
    ).astype(int)

    results.append(
        evaluate_model(
            f"Isolation Forest ({threshold:.2f})",
            y_test,
            if_predictions
        )
    )

    results.append(
        evaluate_model(
            f"Hybrid OR ({threshold:.2f})",
            y_test,
            hybrid_or
        )
    )

    results.append(
        evaluate_model(
            f"Hybrid AND ({threshold:.2f})",
            y_test,
            hybrid_and
        )
    )

    prediction_data[
        f"if_prediction_{threshold:.2f}"
    ] = if_predictions

    prediction_data[
        f"hybrid_or_{threshold:.2f}"
    ] = hybrid_or

    prediction_data[
        f"hybrid_and_{threshold:.2f}"
    ] = hybrid_and


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "hybrid_comparison.csv",
    index=False
)

predictions_df = pd.DataFrame(prediction_data)

predictions_df.to_csv(
    OUTPUT_DIR / "hybrid_predictions.csv",
    index=False
)

summary = {
    "dataset": "UNSW-NB15 Official Test Set",
    "test_records": int(X_test.shape[0]),
    "random_forest_threshold": RF_THRESHOLD,
    "isolation_forest_thresholds": IF_THRESHOLDS,
    "hybrid_strategies": ["OR", "AND"],
    "results": results
}

with open(
    OUTPUT_DIR / "hybrid_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 75)
print("HYBRID DETECTION ANALYSIS COMPLETED")
print("=" * 75)

display_columns = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "false_positive_rate",
    "false_positive",
    "false_negative"
]

print(
    results_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved at:")
print(OUTPUT_DIR)
