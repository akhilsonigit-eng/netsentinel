
import joblib
import numpy as np

from pathlib import Path
from sklearn.ensemble import IsolationForest


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "artifacts" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "isolation_forest.joblib"


class NetworkAnomalyDetector:

    def __init__(
        self,
        contamination=0.01,
        random_state=42
    ):

        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    # ======================================
    # TRAIN MODEL
    # ======================================

    def train(self, normal_training_data):

        if normal_training_data.shape[0] == 0:
            raise ValueError(
                "Training data cannot be empty."
            )

        if normal_training_data.ndim != 2:
            raise ValueError(
                "Training data must be a 2D array or sparse matrix."
            )

        self.model.fit(normal_training_data)

        joblib.dump(self.model, MODEL_PATH)

        print("\nIsolation Forest trained successfully!")
        print(f"Training records: {normal_training_data.shape[0]}")
        print(f"Features: {normal_training_data.shape[1]}")
        print(f"Model saved at: {MODEL_PATH}")

    # ======================================
    # LOAD SAVED MODEL
    # ======================================

    def load_model(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Isolation Forest model not found: {MODEL_PATH}"
            )

        self.model = joblib.load(MODEL_PATH)

        print("Isolation Forest model loaded successfully!")

    # ======================================
    # PREDICT ANOMALIES
    # ======================================

    def predict(self, processed_data):

        # Load saved model if this instance is not trained.
        if not hasattr(self.model, "estimators_"):
            self.load_model()

        predictions = self.model.predict(processed_data)

        # Isolation Forest:
        #  1 = Normal
        # -1 = Anomaly

        return np.where(predictions == -1, 1, 0)

    # ======================================
    # ANOMALY SCORES
    # ======================================

    def anomaly_scores(self, processed_data):

        if not hasattr(self.model, "estimators_"):
            self.load_model()

        # Higher score means more anomalous.
        return -self.model.decision_function(
            processed_data
        )
