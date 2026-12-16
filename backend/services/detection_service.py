
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# ==================================================
# PATH CONFIGURATION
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


# ==================================================
# DETECTION SERVICE
# ==================================================

class DetectionService:

    def __init__(
        self,
        rf_threshold=0.50,
        if_threshold=0.00
    ):

        self.rf_threshold = rf_threshold
        self.if_threshold = if_threshold

        self.preprocessor = None
        self.rf_model = None
        self.if_model = None

        self.feature_columns = None

        self.load_models()

    # --------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------

    def load_models(self):

        required_files = [
            PREPROCESSOR_PATH,
            RF_MODEL_PATH,
            IF_MODEL_PATH
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required artifact not found: {file_path}"
                )

        self.preprocessor = joblib.load(
            PREPROCESSOR_PATH
        )

        self.rf_model = joblib.load(
            RF_MODEL_PATH
        )

        self.if_model = joblib.load(
            IF_MODEL_PATH
        )

        if not hasattr(
            self.preprocessor, "feature_names_in_"
        ):
            raise ValueError(
                "Preprocessor does not contain "
                "the original feature names."
            )

        self.feature_columns = list(
            self.preprocessor.feature_names_in_
        )

        print("Detection models loaded successfully!")
        print(f"Input features: {len(self.feature_columns)}")

    # --------------------------------------------------
    # VALIDATE INPUT
    # --------------------------------------------------

    def validate_input(self, features):

        if not isinstance(features, dict):
            raise ValueError(
                "Features must be provided as a dictionary."
            )

        missing_features = [
            col for col in self.feature_columns
            if col not in features
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        # Preserve the original training feature order.
        input_df = pd.DataFrame(
            [[features[col] for col in self.feature_columns]],
            columns=self.feature_columns
        )

        return input_df

    # --------------------------------------------------
    # RISK CLASSIFICATION
    # --------------------------------------------------

    def get_risk_level(
        self,
        attack_probability,
        anomaly_detected
    ):

        if attack_probability >= 0.95:
            return "Critical"

        if attack_probability >= 0.85:
            return "High"

        if attack_probability >= 0.70:
            return "Medium"

        if anomaly_detected:
            return "Medium"

        return "Low"

    # --------------------------------------------------
    # RECOMMENDATION
    # --------------------------------------------------

    def get_recommendation(
        self,
        prediction,
        anomaly_detected,
        risk_level
    ):

        if prediction == 1 and anomaly_detected:
            return (
                "Investigate immediately. Both detectors "
                "indicate suspicious network activity."
            )

        if prediction == 1:
            return (
                "Investigate the attack prediction and "
                "review the associated network traffic."
            )

        if anomaly_detected:
            return (
                "Review unusual network behavior. "
                "Isolation Forest detected an anomaly."
            )

        return (
            "No alert generated. Continue monitoring "
            "network traffic."
        )

    # --------------------------------------------------
    # MAIN DETECTION FUNCTION
    # --------------------------------------------------

    def detect(self, features):

        start_time = time.perf_counter()

        # Validate raw network features
        input_df = self.validate_input(features)

        # Preprocess input
        processed_data = self.preprocessor.transform(
            input_df
        )

        # ----------------------------------------------
        # RANDOM FOREST PREDICTION
        # ----------------------------------------------

        probabilities = self.rf_model.predict_proba(
            processed_data
        )

        attack_index = np.where(
            self.rf_model.classes_ == 1
        )[0][0]

        attack_probability = float(
            probabilities[0, attack_index]
        )

        prediction = int(
            attack_probability >= self.rf_threshold
        )

        # ----------------------------------------------
        # ISOLATION FOREST ANOMALY DETECTION
        # ----------------------------------------------

        anomaly_score = float(
            -self.if_model.decision_function(
                processed_data
            )[0]
        )

        anomaly_detected = bool(
            anomaly_score >= self.if_threshold
        )

        # ----------------------------------------------
        # FINAL RISK AND RECOMMENDATION
        # ----------------------------------------------

        risk_level = self.get_risk_level(
            attack_probability,
            anomaly_detected
        )

        recommendation = self.get_recommendation(
            prediction,
            anomaly_detected,
            risk_level
        )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        # ----------------------------------------------
        # RESPONSE
        # ----------------------------------------------

        return {
            "prediction": (
                "Attack" if prediction == 1 else "Normal"
            ),

            "prediction_value": prediction,

            "attack_probability": round(
                attack_probability, 4
            ),

            "normal_probability": round(
                1 - attack_probability, 4
            ),

            "anomaly_detected": anomaly_detected,

            "anomaly_score": round(
                anomaly_score, 6
            ),

            "risk_level": risk_level,

            "recommendation": recommendation,

            "models": {
                "primary": "Random Forest",
                "secondary": "Isolation Forest"
            },

            "thresholds": {
                "random_forest": self.rf_threshold,
                "isolation_forest": self.if_threshold
            },

            "processing_time_ms": round(
                processing_time, 3
            )
        }


# ==================================================
# STANDALONE TEST
# ==================================================

if __name__ == "__main__":

    service = DetectionService()

    print("\nDetection service initialized successfully.")

    print(
        "\nRequired input features:",
        len(service.feature_columns)
    )

    print("\nFeature names:")
    print(service.feature_columns)
