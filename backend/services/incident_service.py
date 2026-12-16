
from uuid import uuid4
from math import ceil

from sqlalchemy.orm import Session

from backend.database.models import Incident
from backend.schemas.incident import IncidentCreate


# 1. CREATE INCIDENT
def create_incident(db: Session, incident_data: IncidentCreate):
    incident = Incident(
        incident_id=f"INC-{uuid4().hex[:8].upper()}",
        prediction=incident_data.prediction,
        severity=incident_data.severity,
        confidence=incident_data.confidence,
        source_ip=incident_data.source_ip,
        destination_ip=incident_data.destination_ip,
        description=incident_data.description,
        status="Open"
    )

    db.add(incident)
    db.commit()
    db.refresh(incident)

    return incident


# 2. GET ALL INCIDENTS
def get_all_incidents(db: Session):
    return (
        db.query(Incident)
        .order_by(Incident.created_at.desc())
        .all()
    )


# 3. GET INCIDENT BY ID
def get_incident_by_id(db: Session, incident_id: str):
    return (
        db.query(Incident)
        .filter(Incident.incident_id == incident_id)
        .first()
    )


# 4. UPDATE INCIDENT STATUS
def update_incident_status(db: Session, incident_id: str, status: str):
    incident = get_incident_by_id(db, incident_id)

    if incident is None:
        return None

    incident.status = status
    db.commit()
    db.refresh(incident)

    return incident


# 5. ADVANCED INCIDENT FILTERING
def filter_incidents(
    db: Session,
    status=None,
    severity=None,
    prediction=None,
    min_confidence=None,
    max_confidence=None
):
    query = db.query(Incident)

    if status is not None:
        query = query.filter(Incident.status == status)

    if severity is not None:
        query = query.filter(Incident.severity == severity)

    if prediction is not None:
        query = query.filter(Incident.prediction == prediction)

    if min_confidence is not None:
        query = query.filter(
            Incident.confidence >= min_confidence
        )

    if max_confidence is not None:
        query = query.filter(
            Incident.confidence <= max_confidence
        )

    return (
        query
        .order_by(Incident.created_at.desc())
        .all()
    )


# 6. INCIDENT STATISTICS
def get_incident_statistics(db: Session):

    total = db.query(Incident).count()

    status_breakdown = {
        "open": db.query(Incident).filter(
            Incident.status == "Open"
        ).count(),

        "investigating": db.query(Incident).filter(
            Incident.status == "Investigating"
        ).count(),

        "resolved": db.query(Incident).filter(
            Incident.status == "Resolved"
        ).count()
    }

    severity_breakdown = {
        "critical": db.query(Incident).filter(
            Incident.severity == "Critical"
        ).count(),

        "high": db.query(Incident).filter(
            Incident.severity == "High"
        ).count(),

        "medium": db.query(Incident).filter(
            Incident.severity == "Medium"
        ).count(),

        "low": db.query(Incident).filter(
            Incident.severity == "Low"
        ).count()
    }

    return {
        "total_incidents": total,
        "status_breakdown": status_breakdown,
        "severity_breakdown": severity_breakdown
    }


# 7. PAGINATED INCIDENTS
def get_paginated_incidents(
    db: Session,
    skip: int = 0,
    limit: int = 10
):
    total = db.query(Incident).count()

    incidents = (
        db.query(Incident)
        .order_by(Incident.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    total_pages = ceil(total / limit) if total > 0 else 0

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "total_pages": total_pages,
        "incidents": incidents
    }
