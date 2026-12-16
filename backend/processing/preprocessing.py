
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Target column for binary classification
TARGET_COLUMN = "label"

# Columns that must not be used as input features
DROP_COLUMNS = ["id", "attack_cat", "label"]

# Categorical input features
CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]


def prepare_features(df: pd.DataFrame):
    """
    Separate input features (X) and target (y).
    """

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    X = df.drop(columns=DROP_COLUMNS, errors="ignore")
    y = df[TARGET_COLUMN].copy()

    return X, y


def build_preprocessor(X: pd.DataFrame):
    """
    Build preprocessing pipelines for numerical
    and categorical features.
    """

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

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine both pipelines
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
        remainder="drop"
    )

    return preprocessor


def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Prepare training and testing datasets.

    Fit transformations only on training data to prevent
    data leakage.
    """

    # Separate input features and target
    X_train, y_train = prepare_features(train_df)
    X_test, y_test = prepare_features(test_df)

    # Ensure training and testing feature columns match
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Fit on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform testing data using training-fitted pipeline
    X_test_processed = preprocessor.transform(X_test)

    print("\n========== PREPROCESSING RESULTS ==========")

    print("\nOriginal training shape:", X_train.shape)
    print("Original testing shape:", X_test.shape)

    print("\nProcessed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)

    print("\nTraining target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("\nPreprocessing completed successfully!")

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )


if __name__ == "__main__":

    from backend.ingestion.unsw_loader import load_unsw_dataset

    # Load datasets
    train_df, test_df = load_unsw_dataset()

    # Run preprocessing
    preprocess_data(train_df, test_df)
