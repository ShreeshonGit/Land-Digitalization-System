"""Pydantic schemas for land records, extraction, and duplicate verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class LandRecordBase(BaseModel):
    """Base schema for land record fields."""
    record_id: Optional[str] = Field(default=None, description="Unique record ID (e.g. LR000001)")
    document_id: Optional[str] = Field(default=None, description="Scanned document ID (e.g. DOC000001)")
    document_type: str = Field(default="RoR", description="Type: RoR, Khasra, Jamabandi, Mutation Record, Khatauni")
    language: str = Field(default="Hindi", description="Language/script: Hindi, English, Kaithi, Hindi-English")
    state: str = Field(default="Bihar", description="State name")
    district: str = Field(default="", description="District name")
    tehsil: str = Field(default="", description="Tehsil/Taluka/Circle")
    village: str = Field(default="", description="Village/Mauza")
    owner_name: str = Field(default="", description="Owner name")
    parent_name: Optional[str] = Field(default=None, description="Father/Husband/Parent name")
    khata_number: str = Field(default="", description="Khata/Account number")
    khasra_gata_number: str = Field(default="", description="Khasra/Gata/Plot number")
    plot_number: Optional[str] = Field(default=None, description="Standardized plot identifier")
    area_value: Optional[float] = Field(default=None, description="Land area number")
    area_unit: Optional[str] = Field(default="acre", description="Unit: acre, hectare, sq_m, bigha, katha, dhur")
    land_category: Optional[str] = Field(default="Agricultural", description="Category: Agricultural, Residential, Commercial, Government, Orchard, Pasture")
    crop_type: Optional[str] = Field(default="NA", description="Crop type (e.g. Potato, Wheat, Rice, NA)")
    record_year: Optional[int] = Field(default=None, description="Year of record")
    image_quality: Optional[str] = Field(default="Medium", description="High, Medium, Blurred, Rotated, Faded, Low")
    writing_type: Optional[str] = Field(default="Handwritten", description="Handwritten, Printed, Mixed")
    extraction_confidence: float = Field(default=0.85, ge=0.0, le=1.0, description="Confidence score")
    validation_status: str = Field(default="Valid", description="Valid, Needs Review, Verified, Rejected")
    conflict_type: str = Field(default="None", description="None, Duplicate Record, Ownership Mismatch, Area Mismatch")
    ground_truth_text: Optional[str] = Field(default=None, description="Extracted raw text representation")


class LandRecordResponse(LandRecordBase):
    """Schema for returning land records with database ID and timestamps."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DuplicateCheckRequest(BaseModel):
    """Payload to check if a document or plot already exists."""
    record_id: Optional[str] = None
    document_id: Optional[str] = None
    state: Optional[str] = None
    district: Optional[str] = None
    tehsil: Optional[str] = None
    village: Optional[str] = None
    khata_number: Optional[str] = None
    khasra_gata_number: Optional[str] = None
    owner_name: Optional[str] = None
    area_value: Optional[float] = None


class DuplicateCheckResponse(BaseModel):
    """Result of duplicate / conflict verification."""
    is_duplicate: bool
    conflict_type: str
    message: str
    existing_record: Optional[Dict[str, Any]] = None


class ExtractionResult(BaseModel):
    """Complete extraction result including verification and validation status."""
    record: LandRecordBase
    duplicate_check: DuplicateCheckResponse
    validation_status: str
    needs_human_review: bool
    review_reasons: List[str] = Field(default_factory=list)
    critical_features_found: Dict[str, bool] = Field(default_factory=dict)
    missing_critical_features: List[str] = Field(default_factory=list)


class ValidationUpdateRequest(BaseModel):
    """Payload for human operator updating validation status."""
    validation_status: str = Field(..., description="Valid, Verified, Needs Review, Rejected")
    conflict_type: Optional[str] = Field(default="None")
    corrected_data: Optional[Dict[str, Any]] = None
