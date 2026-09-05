from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()

def get_utc_now():
    return datetime.now(timezone.utc)

class LandRecord(Base):
    """SQLAlchemy model representing digitized land revenue records."""
    __tablename__ = "land_records"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    record_id = Column(String(64), unique=True, index=True, nullable=False)
    document_id = Column(String(64), index=True, nullable=False)
    document_type = Column(String(50), nullable=False, default="RoR")
    language = Column(String(50), nullable=False, default="Hindi")
    state = Column(String(100), nullable=False, index=True)
    district = Column(String(100), nullable=False, index=True)
    tehsil = Column(String(100), nullable=False, index=True)
    village = Column(String(150), nullable=False, index=True)
    owner_name = Column(String(255), nullable=False, index=True)
    parent_name = Column(String(255), nullable=True)
    khata_number = Column(String(50), nullable=False, index=True)
    khasra_gata_number = Column(String(50), nullable=False, index=True)
    plot_number = Column(String(50), nullable=True, index=True)
    area_value = Column(Float, nullable=True)
    area_unit = Column(String(30), nullable=True, default="acre")
    land_category = Column(String(50), nullable=True, default="Agricultural")
    crop_type = Column(String(100), nullable=True, default="NA")
    record_year = Column(Integer, nullable=True)
    image_quality = Column(String(50), nullable=True, default="Medium")
    writing_type = Column(String(50), nullable=True, default="Handwritten")
    extraction_confidence = Column(Float, nullable=False, default=0.85)
    validation_status = Column(String(50), nullable=False, default="Valid", index=True)
    conflict_type = Column(String(100), nullable=False, default="None")
    ground_truth_text = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)

    __table_args__ = (
        Index(
            "ix_composite_plot_lookup",
            "state",
            "district",
            "tehsil",
            "village",
            "khata_number",
            "khasra_gata_number",
        ),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert model instance to a dictionary."""
        return {
            "id": self.id,
            "record_id": self.record_id,
            "document_id": self.document_id,
            "document_type": self.document_type,
            "language": self.language,
            "state": self.state,
            "district": self.district,
            "tehsil": self.tehsil,
            "village": self.village,
            "owner_name": self.owner_name,
            "parent_name": self.parent_name,
            "khata_number": self.khata_number,
            "khasra_gata_number": self.khasra_gata_number,
            "plot_number": self.plot_number,
            "area_value": self.area_value,
            "area_unit": self.area_unit,
            "land_category": self.land_category,
            "crop_type": self.crop_type,
            "record_year": self.record_year,
            "image_quality": self.image_quality,
            "writing_type": self.writing_type,
            "extraction_confidence": self.extraction_confidence,
            "validation_status": self.validation_status,
            "conflict_type": self.conflict_type,
            "ground_truth_text": self.ground_truth_text,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
