from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import sparse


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

OUTPUT_DIR = BASE_DIR / "artifacts" / "false_positive_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Dataset indexes identified as false positives
FALSE_POSITIVE_INDEXES = [74087, 67175]


# ============================================================
# 2. LOAD DATA, MODEL AND PREPROCESSOR
# ============================================================

print("\nLoading dataset, model and preprocessor...")

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

if not PREPROCESSOR_FILE.exists():
    raise FileNotFoundError(
        f"Preprocessor not found: {PREPROCESSOR_FILE}"
    )

df = pd.read_csv(DATA_FILE)

model = joblib.load(MODEL_FILE)
preprocessor = joblib.load(PREPROCESSOR_FILE)

print("All files loaded successfully.")


# ============================================================
# 3. PREPARE INPUT FEATURES AND TARGET
# ============================================================

X = df.drop(
    columns=["id", "label", "attack_cat"],
    errors="ignore"
)

y = df["label"].astype(int)

# Select the false-positive records
X_selected = X.loc[FALSE_POSITIVE_INDEXES].copy()
y_selected = y.loc[FALSE_POSITIVE_INDEXES].copy()

print("\nSelected records:")
print(X_selected.shape)


# ============================================================
# 4. TRANSFORM FEATURES
# ============================================================

X_transformed = preprocessor.transform(X_selected)

# The preprocessor can return a SciPy sparse matrix (csr_matrix),
# which np.asarray cannot turn into a float array. Convert it to
# a dense array first.
if sparse.issparse(X_transformed):
    X_transformed = X_transformed.toarray()

X_transformed = np.asarray(
    X_transformed,
    dtype=np.float64
)

print("\nTransformed feature shape:", X_transformed.shape)


# ============================================================
# 5. PREDICTION RESULTS
# ============================================================

predictions = model.predict(X_transformed)

probabilities = model.predict_proba(X_transformed)

results = pd.DataFrame({
    "dataset_index": FALSE_POSITIVE_INDEXES,
    "actual_label": y_selected.to_numpy(),
    "predicted_label": predictions,
    "prediction_name": [
        "Attack" if value == 1 else "Normal"
        for value in predictions
    ],
    "normal_probability": probabilities[:, 0],
    "attack_probability": probabilities[:, 1]
})

print("\n========== PREDICTION RESULTS ==========")
print(results.to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "false_positive_predictions.csv",
    index=False
)


# ============================================================
# 6. GET TRANSFORMED FEATURE NAMES
# ============================================================

n_samples, n_features = X_transformed.shape

try:
    feature_names = list(
        preprocessor.get_feature_names_out()
    )
except Exception:
    feature_names = []

# Fall back to generated names if the count does not match
if len(feature_names) != n_features:
    print("Using generated feature names.")
    feature_names = [
        f"feature_{i}"
        for i in range(n_features)
    ]

print("\nNumber of transformed features:", len(feature_names))


# ============================================================
# 7. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_output = explainer.shap_values(
    X_transformed,
    check_additivity=False
)


# ============================================================
# 8. NORMALIZE SHAP OUTPUT
# ============================================================

# Handle different SHAP versions and output formats.

if isinstance(shap_output, list):
    # Older SHAP versions: one array per class
    attack_shap_values = np.asarray(
        shap_output[1],
        dtype=np.float64
    )

else:
    # Newer SHAP versions
    shap_output = np.asarray(shap_output)

    if shap_output.ndim == 3:

        if shap_output.shape == (n_samples, n_features, 2):
            attack_shap_values = shap_output[:, :, 1]

        elif shap_output.shape == (n_samples, 2, n_features):
            attack_shap_values = shap_output[:, 1, :]

        else:
            raise ValueError(
                f"Unexpected SHAP dimensions: {shap_output.shape}"
            )

    elif shap_output.ndim == 2:
        attack_shap_values = shap_output

    else:
        raise ValueError(
            f"Unexpected SHAP output: {shap_output.shape}"
        )

attack_shap_values = np.asarray(
    attack_shap_values,
    dtype=np.float64
)


# ============================================================
# 9. VALIDATE DIMENSIONS
# ============================================================

print("\n========== DIMENSION CHECK ==========")
print("Input shape:", X_transformed.shape)
print("SHAP shape:", attack_shap_values.shape)

if attack_shap_values.shape != (n_samples, n_features):
    raise ValueError(
        "SHAP dimensions do not match transformed input. "
        f"Expected {(n_samples, n_features)}, "
        f"received {attack_shap_values.shape}"
    )

print("Feature names:", len(feature_names))
print("SHAP features:", attack_shap_values.shape[1])


# ============================================================
# 10. INDIVIDUAL FALSE POSITIVE ANALYSIS
# ============================================================

for i, dataset_index in enumerate(FALSE_POSITIVE_INDEXES):

    print("\n" + "=" * 60)
    print(f"FALSE POSITIVE: DATASET INDEX {dataset_index}")
    print("=" * 60)

    individual_shap = attack_shap_values[i, :]

    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "feature_value": X_transformed[i, :],
        "shap_value": individual_shap
    })

    explanation_df["absolute_shap"] = (
        explanation_df["shap_value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        by="absolute_shap",
        ascending=False
    )

    print("\nTop 10 influential features:")
    print(
        explanation_df.head(10).to_string(index=False)
    )

    explanation_df.to_csv(
        OUTPUT_DIR / f"false_positive_{dataset_index}_shap.csv",
        index=False
    )


# ============================================================
# 11. COMBINED SHAP VALUES
# ============================================================

combined_df = pd.DataFrame(
    attack_shap_values,
    columns=feature_names
)

combined_df.insert(
    0,
    "dataset_index",
    FALSE_POSITIVE_INDEXES
)

combined_df.to_csv(
    OUTPUT_DIR / "combined_shap_values.csv",
    index=False
)


# ============================================================
# 12. GLOBAL FEATURE IMPORTANCE
# ============================================================

global_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": np.abs(
        attack_shap_values
    ).mean(axis=0)
})

global_importance = global_importance.sort_values(
    by="mean_absolute_shap",
    ascending=False
)

global_importance.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\n========== TOP SHAP FEATURES ==========")
print(global_importance.head(15).to_string(index=False))

print("\nFALSE POSITIVE ANALYSIS COMPLETED!")
print("Output directory:", OUTPUT_DIR)
