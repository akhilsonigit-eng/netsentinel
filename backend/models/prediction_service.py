
import time
import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "artifacts" / "models"
PREPROCESSING_DIR = BASE_DIR / "artifacts" / "preprocessed"


# ==========================================
# 2. PREDICTION SERVICE
# ==========================================

class NetworkPredictionService:

    def __init__(
        self,
        model_type="all_features",
        threshold=0.50
    ):

        self.model_type = model_type

        # Validate threshold
        if not isinstance(threshold, (int, float)):
            raise TypeError("Threshold must be a numeric value.")

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = float(threshold)

        # Select model and preprocessing artifacts
        if model_type == "all_features":

            model_path = (
                MODEL_DIR / "random_forest_all_features.joblib"
            )

            preprocessor_path = (
                PREPROCESSING_DIR
                / "preprocessor_all_features.joblib"
            )

        elif model_type == "top30":

            model_path = (
                MODEL_DIR / "random_forest_top_30.joblib"
            )

            preprocessor_path = (
                PREPROCESSING_DIR
                / "preprocessor_top30_features.joblib"
            )

        else:
            raise ValueError(
                "Invalid model_type. Use 'all_features' or 'top30'."
            )

        # Check artifact availability
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        if not preprocessor_path.exists():
            raise FileNotFoundError(
                f"Preprocessor file not found: {preprocessor_path}"
            )

        # Load trained model
        self.model = joblib.load(model_path)

        # Load fitted preprocessing pipeline
        preprocessing_artifact = joblib.load(preprocessor_path)

        if model_type == "all_features":

            self.preprocessor = preprocessing_artifact
            self.selected_indices = None

        else:

            self.preprocessor = preprocessing_artifact["preprocessor"]

            self.selected_indices = np.asarray(
                preprocessing_artifact["selected_indices"],
                dtype=int
            )

        # Get original input column names
        self.required_columns = list(
            self.preprocessor.feature_names_in_
        )

        if 1 not in self.model.classes_:
            raise ValueError(
                "The trained model does not contain attack class 1."
            )

        print("\nPrediction service initialized successfully!")
        print(f"Model type: {self.model_type}")
        print(f"Threshold: {self.threshold}")
        print(f"Expected raw input columns: {len(self.required_columns)}")
        print(f"Model input features: {self.model.n_features_in_}")

    # ======================================
    # 3. PREPROCESS RAW NETWORK DATA
    # ======================================

    def preprocess_input(self, raw_record):

        if not isinstance(raw_record, dict):
            raise TypeError(
                "Input must be a dictionary containing network features."
            )

        input_df = pd.DataFrame([raw_record])

        # Check required columns
        missing_columns = [
            column
            for column in self.required_columns
            if column not in input_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required input columns: {missing_columns}"
            )

        # Keep exact training column order
        input_df = input_df[self.required_columns]

        # Apply fitted preprocessing pipeline
        processed_data = self.preprocessor.transform(input_df)

        # Select Top 30 features when requested
        if self.selected_indices is not None:

            processed_data = processed_data[
                :, self.selected_indices
            ]

        # Verify model input dimension
        if processed_data.shape[1] != self.model.n_features_in_:
            raise ValueError(
                "Feature dimension mismatch: "
                f"Model expects {self.model.n_features_in_}, "
                f"but preprocessing produced {processed_data.shape[1]}."
            )

        return processed_data

    # ======================================
    # 4. PREDICT NETWORK TRAFFIC
    # ======================================

    def predict(self, raw_record):

        start_time = time.perf_counter()

        # Preprocess input
        processed_data = self.preprocess_input(raw_record)

        # Get prediction probabilities
        probabilities = self.model.predict_proba(processed_data)[0]

        # Map probabilities to their actual class labels
        class_probabilities = dict(
            zip(self.model.classes_, probabilities)
        )

        normal_probability = float(
            class_probabilities.get(0, 0.0)
        )

        attack_probability = float(
            class_probabilities.get(1, 0.0)
        )

        # Apply configurable attack threshold
        prediction = int(
            attack_probability >= self.threshold
        )

        prediction_label = (
            "Attack" if prediction == 1 else "Normal"
        )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "prediction": prediction,
            "prediction_label": prediction_label,
            "normal_probability": round(normal_probability, 4),
            "attack_probability": round(attack_probability, 4),
            "model": self.model_type,
            "threshold": self.threshold,
            "processing_time_ms": round(processing_time, 3)
        }


# ==========================================
# 5. SIMPLE PREDICTION FUNCTION
# ==========================================

def predict_network_traffic(
    raw_record,
    model_type="all_features",
    threshold=0.50
):

    service = NetworkPredictionService(
        model_type=model_type,
        threshold=threshold
    )

    return service.predict(raw_record)


# ==========================================
# 6. LOCAL SMOKE TEST
# ==========================================

if __name__ == "__main__":

    from backend.ingestion.unsw_loader import load_unsw_dataset

    print("\n========== NETSENTINEL PREDICTION TEST ==========")

    _, test_df = load_unsw_dataset()

    # Remove identifier and target columns
    raw_test_data = test_df.drop(
        columns=["id", "label", "attack_cat"]
    )

    sample_record = raw_test_data.iloc[0].to_dict()

    # Test the three candidate thresholds
    for threshold in [0.35, 0.40, 0.50]:

        print(f"\n========== THRESHOLD: {threshold} ==========")

        prediction_service = NetworkPredictionService(
            model_type="all_features",
            threshold=threshold
        )

        result = prediction_service.predict(sample_record)

        for key, value in result.items():
            print(f"{key}: {value}")

    print("\nThreshold smoke test completed.")
