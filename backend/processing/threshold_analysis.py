
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR / "data" / "raw" / "UNSW-NB15"
    / "UNSW_NB15_training-set.csv"
)

MODEL_FILE = (
    BASE_DIR / "artifacts" / "models"
    / "random_forest_all_features.joblib"
)

PREPROCESSOR_FILE = (
    BASE_DIR / "artifacts" / "preprocessed"
    / "preprocessor_all_features.joblib"
)

OUTPUT_DIR = BASE_DIR / "artifacts" / "threshold_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading training data, model and preprocessor...")

df = pd.read_csv(DATA_FILE)

X = df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

y = df["label"].astype(int)

# Reproduce the original stratified validation split.
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_FILE)
preprocessor = joblib.load(PREPROCESSOR_FILE)

X_val_transformed = preprocessor.transform(X_val)

print("Validation shape:", X_val_transformed.shape)

# Probability of class 1 (Attack)
attack_probabilities = model.predict_proba(
    X_val_transformed
)[:, 1]

thresholds = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75
]

results = []

for threshold in thresholds:

    predictions = (
        attack_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "accuracy": np.mean(predictions == y_val),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "threshold_comparison.csv",
    index=False
)

print("\n========== THRESHOLD COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_DIR / "threshold_comparison.csv")

print("\nTHRESHOLD ANALYSIS COMPLETED!")
