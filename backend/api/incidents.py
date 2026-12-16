
from typing import List, Optional, Literal

from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session

from backend.database.connection import get_db

from backend.schemas.incident import (
    IncidentCreate,
    IncidentResponse,
    IncidentStatusUpdate,
    IncidentPageResponse
)

from backend.services import incident_service


router = APIRouter(
    prefix="/incidents",
    tags=["Incident Management"]
)


# 1. CREATE INCIDENT
@router.post(
    "/",
    response_model=IncidentResponse,
    status_code=status.HTTP_201_CREATED
)
def create_new_incident(
    incident_data: IncidentCreate,
    db: Session = Depends(get_db)
):
    return incident_service.create_incident(db, incident_data)


# 2. LIST ALL INCIDENTS
@router.get("/", response_model=List[IncidentResponse])
def list_incidents(db: Session = Depends(get_db)):
    return incident_service.get_all_incidents(db)


# 3. INCIDENT STATISTICS
@router.get("/statistics")
def incident_statistics(db: Session = Depends(get_db)):
    return incident_service.get_incident_statistics(db)


# 4. ADVANCED INCIDENT FILTERING
@router.get("/filter", response_model=List[IncidentResponse])
def filter_incidents(
    status: Optional[
        Literal["Open", "Investigating", "Resolved"]
    ] = None,

    severity: Optional[
        Literal["Critical", "High", "Medium", "Low"]
    ] = None,

    prediction: Optional[
        Literal["Attack", "Normal"]
    ] = None,

    min_confidence: Optional[float] = Query(
        default=None, ge=0, le=1
    ),

    max_confidence: Optional[float] = Query(
        default=None, ge=0, le=1
    ),

    db: Session = Depends(get_db)
):
    if (
        min_confidence is not None
        and max_confidence is not None
        and min_confidence > max_confidence
    ):
        raise HTTPException(
            status_code=422,
            detail="min_confidence cannot be greater than max_confidence"
        )

    return incident_service.filter_incidents(
        db,
        status=status,
        severity=severity,
        prediction=prediction,
        min_confidence=min_confidence,
        max_confidence=max_confidence
    )


# 5. PAGINATED INCIDENTS
@router.get(
    "/paginated",
    response_model=IncidentPageResponse
)
def paginated_incidents(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    return incident_service.get_paginated_incidents(
        db,
        skip=skip,
        limit=limit
    )


# 6. GET INCIDENT BY ID
@router.get("/{incident_id}", response_model=IncidentResponse)
def get_incident(
    incident_id: str,
    db: Session = Depends(get_db)
):
    incident = incident_service.get_incident_by_id(
        db,
        incident_id
    )

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found"
        )

    return incident


# 7. UPDATE INCIDENT STATUS
@router.patch(
    "/{incident_id}/status",
    response_model=IncidentResponse
)
def change_incident_status(
    incident_id: str,
    update_data: IncidentStatusUpdate,
    db: Session = Depends(get_db)
):
    incident = incident_service.update_incident_status(
        db,
        incident_id,
        update_data.status
    )

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found"
        )

    return incident
