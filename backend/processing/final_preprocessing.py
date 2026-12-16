
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.ingestion.unsw_loader import load_unsw_dataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_STATE = 42
TARGET_COLUMN = "label"

DROP_COLUMNS = [
    "id",
    "label",
    "attack_cat"
]

CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]

VALIDATION_SIZE = 0.20
TOP_FEATURE_COUNT = 30

BASE_DIR = Path(__file__).resolve().parents[2]

RANKING_FILE = (
    BASE_DIR
    / "artifacts"
    / "feature_selection_evaluation"
    / "validation_feature_ranking.csv"
)

OUTPUT_DIR = BASE_DIR / "artifacts" / "preprocessed"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. SEPARATE INPUT AND TARGET
# ==========================================

def prepare_data(df):

    print("\nPreparing input features and target...")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    X = df.drop(
        columns=DROP_COLUMNS,
        errors="ignore"
    ).copy()

    y = df[TARGET_COLUMN].copy()

    return X, y


# ==========================================
# 3. BUILD PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor(X):

    categorical_columns = [
        column
        for column in CATEGORICAL_FEATURES
        if column in X.columns
    ]

    numerical_columns = [
        column
        for column in X.columns
        if column not in categorical_columns
    ]

    # Numerical pipeline
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical pipeline
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


# ==========================================
# 4. LOAD TOP 30 FEATURE RANKING
# ==========================================

def load_selected_features():

    if not RANKING_FILE.exists():
        raise FileNotFoundError(
            f"Feature ranking file not found: {RANKING_FILE}"
        )

    ranking_df = pd.read_csv(RANKING_FILE)

    if "Feature" not in ranking_df.columns:
        raise ValueError(
            "The ranking CSV must contain a 'Feature' column."
        )

    selected_features = (
        ranking_df["Feature"]
        .dropna()
        .head(TOP_FEATURE_COUNT)
        .tolist()
    )

    if len(selected_features) != TOP_FEATURE_COUNT:
        raise ValueError(
            f"Expected {TOP_FEATURE_COUNT} ranked features, "
            f"but found {len(selected_features)}."
        )

    print("\nSelected Top 30 features:")

    for index, feature in enumerate(selected_features, start=1):
        print(f"{index:2}. {feature}")

    return selected_features


# ==========================================
# 5. PREPROCESS TRAIN, VALIDATION AND TEST
# ==========================================

def preprocess_datasets():

    print("\n========== FINAL PREPROCESSING STARTED ==========")

    # Load datasets
    train_df, test_df = load_unsw_dataset()

    # Separate input and target
    X, y = prepare_data(train_df)
    X_test, y_test = prepare_data(test_df)

    # Check feature schema
    if list(X.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing input columns do not match."
        )

    # Split training data into train and validation
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n========== DATA SPLIT ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_valid.shape)
    print("Testing:", X_test.shape)

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    print("\nFitting preprocessing pipeline on training data...")

    # Fit ONLY on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation and test using fitted pipeline
    X_valid_processed = preprocessor.transform(X_valid)
    X_test_processed = preprocessor.transform(X_test)

    # Get encoded feature names
    feature_names = preprocessor.get_feature_names_out()

    print("\n========== ALL FEATURES ==========")

    print("Training:", X_train_processed.shape)
    print("Validation:", X_valid_processed.shape)
    print("Testing:", X_test_processed.shape)

    # Save full preprocessing pipeline
    joblib.dump(
        preprocessor,
        OUTPUT_DIR / "preprocessor_all_features.joblib"
    )

    # Load selected Top 30 features
    selected_features = load_selected_features()

    # Map feature names to their column positions
    feature_positions = {
        feature: index
        for index, feature in enumerate(feature_names)
    }

    missing_features = [
        feature
        for feature in selected_features
        if feature not in feature_positions
    ]

    if missing_features:
        raise ValueError(
            "Selected features are missing from the fitted "
            f"preprocessor: {missing_features}"
        )

    selected_indices = [
        feature_positions[feature]
        for feature in selected_features
    ]

    # Select Top 30 encoded features
    X_train_top30 = X_train_processed[:, selected_indices]
    X_valid_top30 = X_valid_processed[:, selected_indices]
    X_test_top30 = X_test_processed[:, selected_indices]

    print("\n========== TOP 30 FEATURES ==========")

    print("Training:", X_train_top30.shape)
    print("Validation:", X_valid_top30.shape)
    print("Testing:", X_test_top30.shape)

    # Save Top 30 preprocessing information
    top30_artifact = {
        "preprocessor": preprocessor,
        "selected_features": selected_features,
        "selected_indices": selected_indices
    }

    joblib.dump(
        top30_artifact,
        OUTPUT_DIR / "preprocessor_top30_features.joblib"
    )

    # Save selected feature names
    pd.DataFrame({
        "Selected Features": selected_features
    }).to_csv(
        OUTPUT_DIR / "selected_top30_features.csv",
        index=False
    )

    print("\n========== PREPROCESSING COMPLETED ==========")

    print("\nArtifacts saved in:")
    print(OUTPUT_DIR)

    return {
        "X_train": X_train_processed,
        "X_valid": X_valid_processed,
        "X_test": X_test_processed,
        "X_train_top30": X_train_top30,
        "X_valid_top30": X_valid_top30,
        "X_test_top30": X_test_top30,
        "y_train": y_train,
        "y_valid": y_valid,
        "y_test": y_test,
        "feature_names": feature_names,
        "selected_features": selected_features
    }


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    datasets = preprocess_datasets()

    print("\nAll preprocessing datasets are ready for ML training.")
