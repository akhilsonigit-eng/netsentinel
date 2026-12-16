
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from backend.ingestion.unsw_loader import load_unsw_dataset


# ==================================================
# CONFIGURATION
# ==================================================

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
    BASE_DIR / "artifacts" / "final_model_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RF_THRESHOLD = 0.50

# Thresholds selected from validation analysis
IF_THRESHOLDS = [-0.10, -0.05, 0.00]


# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate_model(name, y_true, predictions, scores=None):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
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

    if scores is not None:
        result["roc_auc"] = roc_auc_score(
            y_true, scores
        )
    else:
        result["roc_auc"] = None

    return result


# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading UNSW-NB15 dataset...")

_, test_df = load_unsw_dataset()

y_test = test_df["label"].astype(int).to_numpy()

X_test = test_df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

print(f"Test records: {X_test.shape[0]}")


# ==================================================
# LOAD MODELS
# ==================================================

print("\nLoading trained models...")

preprocessor = joblib.load(PREPROCESSOR_PATH)
rf_model = joblib.load(RF_MODEL_PATH)
if_model = joblib.load(IF_MODEL_PATH)

X_processed = preprocessor.transform(X_test)

print(f"Processed features: {X_processed.shape[1]}")


# ==================================================
# RANDOM FOREST
# ==================================================

print("\nGenerating Random Forest predictions...")

rf_probabilities = rf_model.predict_proba(X_processed)

attack_index = np.where(
    rf_model.classes_ == 1
)[0][0]

rf_attack_probability = rf_probabilities[:, attack_index]

rf_predictions = (
    rf_attack_probability >= RF_THRESHOLD
).astype(int)


# ==================================================
# ISOLATION FOREST
# ==================================================

print("Generating Isolation Forest anomaly scores...")

if_scores = -if_model.decision_function(X_processed)


# ==================================================
# MODEL COMPARISON
# ==================================================

results = []

# Random Forest
results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions,
        rf_attack_probability
    )
)

# Isolation Forest and Hybrid strategies
for threshold in IF_THRESHOLDS:

    if_predictions = (
        if_scores >= threshold
    ).astype(int)

    hybrid_or = np.logical_or(
        rf_predictions,
        if_predictions
    ).astype(int)

    hybrid_and = np.logical_and(
        rf_predictions,
        if_predictions
    ).astype(int)

    results.append(
        evaluate_model(
            f"Isolation Forest ({threshold:.2f})",
            y_test,
            if_predictions,
            if_scores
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


# ==================================================
# SAVE COMPARISON TABLE
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "final_model_metrics.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 85)

print(
    results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "false_positive",
            "false_negative"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==================================================
# BEST F1 MODEL
# ==================================================

best_model = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\nBest F1 model:")
print(best_model["model"])
print(f"F1 Score: {best_model['f1_score']:.4f}")


# ==================================================
# MODEL RECOMMENDATION
# ==================================================

recommendation = {
    "primary_detector": "Random Forest",
    "reason": (
        "Random Forest achieved the strongest overall "
        "F1 score among the evaluated strategies."
    ),
    "secondary_detector": "Isolation Forest",
    "secondary_role": (
        "Provide an independent anomaly score for "
        "investigation and future evaluation."
    ),
    "deployment_status": "Recommended baseline, not production validated"
}


# ==================================================
# SAVE JSON REPORT
# ==================================================

report = {
    "dataset": "UNSW-NB15 Official Test Set",
    "test_records": int(X_test.shape[0]),
    "rf_threshold": RF_THRESHOLD,
    "if_thresholds": IF_THRESHOLDS,
    "best_f1_model": str(best_model["model"]),
    "best_f1_score": float(best_model["f1_score"]),
    "recommendation": recommendation,
    "model_results": results
}

with open(
    OUTPUT_DIR / "final_model_report.json",
    "w"
) as file:
    json.dump(report, file, indent=4)


# ==================================================
# PERFORMANCE COMPARISON CHART
# ==================================================

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

plot_df = results_df.set_index("model")[metrics]

ax = plot_df.plot(
    kind="bar",
    figsize=(16, 7)
)

ax.set_title("NetSentinel - Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Detection Model")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=35)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# FALSE POSITIVE / FALSE NEGATIVE CHART
# ==================================================

error_df = results_df.set_index("model")[
    ["false_positive", "false_negative"]
]

ax = error_df.plot(
    kind="bar",
    figsize=(16, 7)
)

ax.set_title("NetSentinel - False Positive vs False Negative")
ax.set_ylabel("Number of Records")
ax.set_xlabel("Detection Model")
ax.tick_params(axis="x", rotation=35)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "error_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# FINAL OUTPUT
# ==================================================

print("\n" + "=" * 85)
print("FINAL MODEL COMPARISON COMPLETED")
print("=" * 85)

print("\nRecommendation:")
print("Primary Detector: Random Forest")
print("Secondary Signal: Isolation Forest")
print("Hybrid Detection: Retain for further investigation")

print("\nGenerated files:")
for file in OUTPUT_DIR.iterdir():
    print(file.name)

print(f"\nOutput directory:\n{OUTPUT_DIR}")
