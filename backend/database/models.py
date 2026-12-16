from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text
)

from backend.database.connection import Base


class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)

    incident_id = Column(
        String(50),
        unique=True,
        index=True,
        nullable=False
    )

    prediction = Column(String(20), nullable=False)

    severity = Column(
        String(20),
        default="Medium",
        index=True
    )

    confidence = Column(Float, nullable=False)

    source_ip = Column(String(45), nullable=True)
    destination_ip = Column(String(45), nullable=True)

    status = Column(
        String(30),
        default="Open",
        index=True
    )

    description = Column(Text, nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        index=True
    )
