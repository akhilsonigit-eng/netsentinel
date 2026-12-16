

from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field, ConfigDict


# 1. CREATE INCIDENT

class IncidentCreate(BaseModel):
    prediction: Literal["Attack", "Normal"]
    severity: Literal["Critical", "High", "Medium", "Low"] = "Medium"
    confidence: float = Field(ge=0, le=1)

    source_ip: str | None = None
    destination_ip: str | None = None

    description: str | None = None


# 2. UPDATE INCIDENT STATUS

class IncidentStatusUpdate(BaseModel):
    status: Literal["Open", "Investigating", "Resolved"]


# 3. INCIDENT RESPONSE

class IncidentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    incident_id: str
    prediction: str
    severity: str
    confidence: float

    source_ip: str | None
    destination_ip: str | None

    status: str
    description: str | None
    created_at: datetime


# 4. PAGINATION RESPONSE

class IncidentPageResponse(BaseModel):
    total: int
    skip: int
    limit: int
    total_pages: int
    incidents: List[IncidentResponse]
