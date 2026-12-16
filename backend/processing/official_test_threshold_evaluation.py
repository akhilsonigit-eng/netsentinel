
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "UNSW-NB15"
    / "UNSW_NB15_testing-set.csv"
)

MODEL_FILE = (
    BASE_DIR
    / "artifacts"
    / "models"
    / "random_forest_all_features.joblib"
)

PREPROCESSOR_FILE = (
    BASE_DIR
    / "artifacts"
    / "preprocessed"
    / "preprocessor_all_features.joblib"
)

OUTPUT_DIR = (
    BASE_DIR
    / "artifacts"
    / "official_test_threshold_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.35, 0.40, 0.50]


# ============================================================
# 2. CHECK FILES
# ============================================================

print("\nChecking required files...")

for file_path in [DATA_FILE, MODEL_FILE, PREPROCESSOR_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

print("All required files found.")


# ============================================================
# 3. LOAD DATA, MODEL AND PREPROCESSOR
# ============================================================

print("\nLoading official test data, model and preprocessor...")

df = pd.read_csv(DATA_FILE)

model = joblib.load(MODEL_FILE)
preprocessor = joblib.load(PREPROCESSOR_FILE)

print("Dataset shape:", df.shape)


# ============================================================
# 4. PREPARE FEATURES AND TARGET
# ============================================================

if "label" not in df.columns:
    raise ValueError("Target column 'label' is missing.")

y_test = df["label"].astype(int)

X_test = df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

# Ensure the raw feature columns match the fitted preprocessor.
if hasattr(preprocessor, "feature_names_in_"):
    expected_columns = list(preprocessor.feature_names_in_)

    missing_columns = [
        col for col in expected_columns
        if col not in X_test.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input features: {missing_columns}"
        )

    X_test = X_test[expected_columns]

print("Raw test feature shape:", X_test.shape)


# ============================================================
# 5. TRANSFORM TEST FEATURES
# ============================================================

print("\nTransforming test features...")

X_transformed = preprocessor.transform(X_test)

print("Transformed test shape:", X_transformed.shape)


# ============================================================
# 6. GET ATTACK PROBABILITIES
# ============================================================

print("\nCalculating prediction probabilities...")

if not hasattr(model, "predict_proba"):
    raise ValueError("The loaded model does not support predict_proba.")

classes = list(model.classes_)

if 1 not in classes:
    raise ValueError(
        f"Attack class 1 not found in model classes: {classes}"
    )

attack_class_index = classes.index(1)

probabilities = model.predict_proba(X_transformed)

attack_probabilities = probabilities[:, attack_class_index]

if not np.isfinite(attack_probabilities).all():
    raise ValueError("Invalid values found in prediction probabilities.")

print("Probability calculation completed.")
print("Number of test records:", len(y_test))


# ============================================================
# 7. EVALUATE EACH THRESHOLD
# ============================================================

print("\n========== THRESHOLD EVALUATION ==========")

results = []
prediction_details = []

for threshold in THRESHOLDS:

    # Classify as attack when attack probability >= threshold
    predictions = (
        attack_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    })

    prediction_details.append(
        pd.DataFrame({
            "dataset_index": df.index,
            "actual_label": y_test,
            "attack_probability": attack_probabilities,
            "threshold": threshold,
            "predicted_label": predictions,
        })
    )

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1-score:          {f1:.4f}")
    print(f"True negatives:    {tn}")
    print(f"False positives:   {fp}")
    print(f"False negatives:   {fn}")
    print(f"True positives:    {tp}")


# ============================================================
# 8. SAVE COMPARISON CSV
# ============================================================

comparison_df = pd.DataFrame(results)

comparison_file = OUTPUT_DIR / "threshold_comparison.csv"

comparison_df.to_csv(
    comparison_file,
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))


# ============================================================
# 9. SAVE INDIVIDUAL PREDICTIONS
# ============================================================

details_df = pd.concat(
    prediction_details,
    ignore_index=True
)

details_file = OUTPUT_DIR / "threshold_predictions.csv"

details_df.to_csv(
    details_file,
    index=False
)


# ============================================================
# 10. SAVE CONFUSION MATRIX PLOTS
# ============================================================

for result in results:

    threshold = result["threshold"]

    predictions = (
        attack_probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, cmap="Blues")

    ax.set_title(
        f"Confusion Matrix - Threshold {threshold:.2f}"
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Normal", "Attack"])

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    plot_file = (
        OUTPUT_DIR
        / f"confusion_matrix_{int(threshold * 100)}.png"
    )

    fig.savefig(plot_file, dpi=150)
    plt.close(fig)


# ============================================================
# 11. SAVE JSON SUMMARY
# ============================================================

summary = {
    "project": "NetSentinel",
    "dataset": "UNSW-NB15 official testing set",
    "model": "Random Forest - all features",
    "test_records": int(len(y_test)),
    "thresholds_evaluated": THRESHOLDS,
    "results": results,
    "note": (
        "This is a final threshold audit. The official test "
        "dataset was previously used for baseline evaluation."
    ),
}

summary_file = (
    OUTPUT_DIR / "threshold_evaluation_summary.json"
)

with open(summary_file, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# 12. COMPLETION
# ============================================================

print("\n========== FILES SAVED ==========")
print(comparison_file)
print(details_file)
print(summary_file)

print("\nConfusion matrix images saved for all thresholds.")

print("\nOFFICIAL TEST THRESHOLD EVALUATION COMPLETED!")
