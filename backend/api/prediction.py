
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.models.prediction_service import NetworkPredictionService
from backend.services.detection_service import DetectionService
from backend.database.connection import get_db
from backend.schemas.incident import IncidentCreate
from backend.services import incident_service


router = APIRouter(tags=["Prediction"])


# ==================================================
# REQUEST SCHEMAS
# ==================================================

class PredictionRequest(BaseModel):

    features: dict[str, Any] = Field(
        ...,
        description="Raw network traffic features"
    )

    model_type: str = "all_features"

    threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0
    )


class DetectionRequest(BaseModel):

    features: dict[str, Any] = Field(
        ...,
        description="Raw network traffic features"
    )

    rf_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0
    )

    if_threshold: float = Field(
        default=0.00,
        description="Isolation Forest anomaly score threshold"
    )


# ==================================================
# RESPONSE SCHEMAS
# ==================================================

class PredictionResponse(BaseModel):

    prediction: int
    prediction_label: str
    normal_probability: float
    attack_probability: float
    model: str
    threshold: float
    processing_time_ms: float


class DetectionResponse(BaseModel):

    prediction: str
    prediction_value: int
    attack_probability: float
    normal_probability: float

    anomaly_detected: bool
    anomaly_score: float

    risk_level: str
    recommendation: str

    models: dict[str, str]
    thresholds: dict[str, float]

    processing_time_ms: float


# ==================================================
# CACHED MODEL SERVICES
# ==================================================

@lru_cache(maxsize=6)
def get_prediction_service(
    model_type: str,
    threshold: float
):
    return NetworkPredictionService(
        model_type=model_type,
        threshold=threshold
    )


@lru_cache(maxsize=6)
def get_detection_service(
    rf_threshold: float,
    if_threshold: float
):
    return DetectionService(
        rf_threshold=rf_threshold,
        if_threshold=if_threshold
    )


# ==================================================
# INCIDENT SEVERITY
# ==================================================

def determine_severity(attack_probability: float):

    if attack_probability >= 0.95:
        return "Critical"

    elif attack_probability >= 0.85:
        return "High"

    elif attack_probability >= 0.70:
        return "Medium"

    return "Low"


# ==================================================
# AUTOMATIC INCIDENT CREATION
# ==================================================

def create_attack_incident(
    db: Session,
    features: dict,
    attack_probability: float,
    detection_details: str
):

    severity = determine_severity(
        attack_probability
    )

    incident_data = IncidentCreate(
        prediction="Attack",
        severity=severity,
        confidence=attack_probability,

        source_ip=(
            features.get("srcip")
            or features.get("src_ip")
        ),

        destination_ip=(
            features.get("dstip")
            or features.get("dst_ip")
        ),

        description=detection_details
    )

    return incident_service.create_incident(
        db,
        incident_data
    )


# ==================================================
# EXISTING PREDICTION ENDPOINT
# ==================================================

@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_network(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):

    try:

        service = get_prediction_service(
            request.model_type,
            request.threshold
        )

        result = service.predict(
            request.features
        )

        if result["prediction"] == 1:

            create_attack_incident(
                db=db,
                features=request.features,
                attack_probability=result["attack_probability"],
                detection_details=(
                    "Suspicious network traffic detected "
                    "by the NetSentinel Random Forest model."
                )
            )

        return result

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ==================================================
# NEW HYBRID DETECTION ENDPOINT
# ==================================================

@router.post(
    "/detect",
    response_model=DetectionResponse
)
def detect_network(
    request: DetectionRequest,
    db: Session = Depends(get_db)
):

    try:

        # Step 1: Load dual-model detection service
        service = get_detection_service(
            request.rf_threshold,
            request.if_threshold
        )

        # Step 2: Run both detectors
        result = service.detect(
            request.features
        )

        # Step 3: Create incident for RF attack prediction
        if result["prediction_value"] == 1:

            anomaly_status = (
                "Isolation Forest also detected an anomaly."
                if result["anomaly_detected"]
                else "Isolation Forest did not flag this record."
            )

            create_attack_incident(
                db=db,
                features=request.features,
                attack_probability=result["attack_probability"],
                detection_details=(
                    "Suspicious network traffic detected "
                    "by NetSentinel Random Forest. "
                    + anomaly_status
                )
            )

        # Step 4: Return combined detection result
        return result

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(error)}"
        )
