"""FastAPI REST API Server for Kaithi-Drishyam."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

from kaithi_drishyam.config import settings
from kaithi_drishyam.document_io import (
    SUPPORTED_DOCUMENT_FORMATS,
    DocumentLoadError,
    decode_uploaded_document,
)
from kaithi_drishyam.pipeline import DocumentPipeline
from kaithi_drishyam.recognition import MultilingualOCRError


app = FastAPI(
    title="Kaithi-Drishyam OCR API",
    description=(
        "REST API for historical Kaithi script land record digitization "
        "and Hindi modernization"
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline singleton instance
_pipeline: Optional[DocumentPipeline] = None


def get_pipeline() -> DocumentPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = DocumentPipeline(use_gpu=settings.use_gpu, use_bhashini_denoiser=False)
    return _pipeline


class TextLineResponse(BaseModel):
    bounding_box: tuple[int, int, int, int]
    reading_order: int
    confidence: float


class ProcessResponse(BaseModel):
    status: str = "success"
    filename: str
    page_count: int
    language_mode: str
    detected_lines_count: int
    raw_kaithi_text: str
    devanagari_text: str
    modern_hindi_text: str
    legal_term_mappings: dict[str, str]
    mean_confidence: float
    processing_time_sec: float
    detected_lines: list[TextLineResponse]


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "kaithi-drishyam",
        "version": "0.1.0",
        "device": settings.device,
    }


@app.post("/process", response_model=ProcessResponse)
async def process_document(
    file: UploadFile = File(...),
    apply_deskew: bool = Form(default=True),
    apply_denoising: bool = Form(default=True),
    apply_modernization: bool = Form(default=True),
    language_mode: str = Form(default="auto"),
):
    """Upload and digitize a historical Kaithi document image."""
    file_suffix = Path(file.filename or "doc.png").suffix.lower()
    if file_suffix not in SUPPORTED_DOCUMENT_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported format '{file_suffix}'. "
                f"Supported: {sorted(SUPPORTED_DOCUMENT_FORMATS)}"
            ),
        )
    if language_mode not in {"auto", "kaithi", "multilingual"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="language_mode must be one of: auto, kaithi, multilingual",
        )

    try:
        content = await file.read()
        loaded = decode_uploaded_document(file.filename or "document", content)

        pipeline = get_pipeline()
        doc_result = pipeline.process(
            image=loaded,
            apply_deskew=apply_deskew,
            apply_denoising=apply_denoising,
            apply_modernization=apply_modernization,
            language_mode=language_mode,
        )

        detected_lines = [
            TextLineResponse(
                bounding_box=line.bounding_box,
                reading_order=line.reading_order,
                confidence=line.confidence_score,
            )
            for line in doc_result.processed_lines
        ]

        raw_kaithi = "\n".join(r.kaithi_text for r in doc_result.recognition_results)
        devanagari = doc_result.transliteration_result.devanagari_text
        modern_hindi = doc_result.final_text

        return ProcessResponse(
            filename=file.filename or "document",
            page_count=doc_result.page_count,
            language_mode=doc_result.source_language_mode,
            detected_lines_count=len(doc_result.processed_lines),
            raw_kaithi_text=raw_kaithi,
            devanagari_text=devanagari,
            modern_hindi_text=modern_hindi,
            legal_term_mappings=doc_result.transliteration_result.legal_term_mappings,
            mean_confidence=doc_result.accuracy_metrics.get("mean_confidence", 0.0),
            processing_time_sec=doc_result.processing_time,
            detected_lines=detected_lines,
        )

    except HTTPException:
        raise
    except DocumentLoadError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except MultilingualOCRError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"{e} Install Tesseract OCR with eng/hin language packs "
                "for multilingual mode."
            ),
        )
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal document processing error: {str(e)}",
        )


# ==========================================
# Database & Extraction API Endpoints
# ==========================================

from fastapi import Depends, Query
from sqlalchemy.orm import Session
from kaithi_drishyam.database.models import LandRecord
from kaithi_drishyam.database.repository import LandRecordRepository
from kaithi_drishyam.database.seeder import seed_records_from_csv
from kaithi_drishyam.database.session import get_db, init_db
from kaithi_drishyam.extraction.extractor import LandRecordExtractor
from kaithi_drishyam.extraction.schemas import (
    DuplicateCheckRequest,
    DuplicateCheckResponse,
    ExtractionResult,
    LandRecordBase,
    LandRecordResponse,
    ValidationUpdateRequest,
)


@app.on_event("startup")
def startup_event():
    """Initialize database tables on startup."""
    init_db()


@app.post("/api/v1/records/verify-duplicate", response_model=DuplicateCheckResponse)
def verify_duplicate(
    payload: DuplicateCheckRequest,
    db: Session = Depends(get_db),
):
    """Check if a scanned document or plot record already exists in the database."""
    repo = LandRecordRepository(db)
    is_dup, conf_type, existing, msg = repo.check_duplicate_or_conflict(payload.model_dump())
    return DuplicateCheckResponse(
        is_duplicate=is_dup,
        conflict_type=conf_type,
        message=msg,
        existing_record=existing.to_dict() if existing else None,
    )


@app.post("/api/v1/records/extract-and-save", response_model=ExtractionResult)
async def extract_and_save_record(
    file: Optional[UploadFile] = File(default=None),
    raw_text: Optional[str] = Form(default=None),
    document_type: str = Form(default="RoR"),
    language: str = Form(default="Hindi"),
    save_to_db: bool = Form(default=True),
    db: Session = Depends(get_db),
):
    """
    Process image or text, extract 24 structured land record fields,
    run duplicate/conflict checks against MySQL/SQLite, and optionally persist.
    """
    ocr_conf = 0.88
    extracted_text = raw_text or ""
    image_quality = "Medium"
    writing_type = "Handwritten"

    if file is not None:
        try:
            content = await file.read()
            loaded = decode_uploaded_document(file.filename or "doc.png", content)
            pipeline = get_pipeline()
            doc_result = pipeline.process(image=loaded)
            extracted_text = doc_result.final_text or "\n".join(r.kaithi_text for r in doc_result.recognition_results)
            ocr_conf = doc_result.accuracy_metrics.get("mean_confidence", 0.85)
        except Exception as e:
            logger.warning(f"OCR Pipeline fallback on uploaded image: {e}")
            extracted_text = extracted_text or "Scanned Document"

    if not extracted_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either a document file or raw_text must be provided for extraction.",
        )

    extractor = LandRecordExtractor()
    extraction_res = extractor.extract_from_text(
        text=extracted_text,
        ocr_confidence=ocr_conf,
        image_quality=image_quality,
        writing_type=writing_type,
        language=language,
        document_type=document_type,
        session=db,
    )

    # Save to database if requested and not an exact duplicate
    if save_to_db and not extraction_res.duplicate_check.is_duplicate:
        repo = LandRecordRepository(db)
        rec_data = extraction_res.record.model_dump()
        new_record = LandRecord(**rec_data)
        repo.save(new_record)

    return extraction_res


@app.get("/api/v1/records", response_model=list[LandRecordResponse])
def get_records(
    state: Optional[str] = None,
    district: Optional[str] = None,
    validation_status: Optional[str] = None,
    conflict_type: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """List and filter land records from the database."""
    repo = LandRecordRepository(db)
    records = repo.list_records(
        limit=limit,
        offset=offset,
        state=state,
        district=district,
        validation_status=validation_status,
        conflict_type=conflict_type,
        search_query=search,
    )
    return [LandRecordResponse.model_validate(r.to_dict()) for r in records]


@app.get("/api/v1/records/review-queue", response_model=list[LandRecordResponse])
def get_review_queue(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Retrieve list of records flagged as 'Needs Review' for human verification."""
    repo = LandRecordRepository(db)
    records = repo.list_records(limit=limit, offset=offset, validation_status="Needs Review")
    return [LandRecordResponse.model_validate(r.to_dict()) for r in records]


@app.get("/api/v1/records/{record_id}", response_model=LandRecordResponse)
def get_single_record(
    record_id: str,
    db: Session = Depends(get_db),
):
    """Fetch single land record by its unique record ID."""
    repo = LandRecordRepository(db)
    record = repo.find_by_record_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Record {record_id} not found")
    return LandRecordResponse.model_validate(record.to_dict())


@app.put("/api/v1/records/{record_id}/validate", response_model=LandRecordResponse)
def validate_record(
    record_id: str,
    payload: ValidationUpdateRequest,
    db: Session = Depends(get_db),
):
    """Human review approval / rejection endpoint."""
    repo = LandRecordRepository(db)
    record = repo.find_by_record_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Record {record_id} not found")

    record.validation_status = payload.validation_status
    if payload.conflict_type is not None:
        record.conflict_type = payload.conflict_type

    if payload.corrected_data:
        for k, v in payload.corrected_data.items():
            if hasattr(record, k) and k not in {"id", "record_id", "created_at"}:
                setattr(record, k, v)

    db.flush()
    return LandRecordResponse.model_validate(record.to_dict())


@app.post("/api/v1/records/seed")
def seed_database():
    """Seed land records database from sample dataset CSV."""
    try:
        total, inserted, skipped = seed_records_from_csv()
        return {
            "status": "success",
            "message": f"Seeded dataset successfully: {inserted} inserted, {skipped} skipped duplicates (Total: {total}).",
            "total": total,
            "inserted": inserted,
            "skipped": skipped,
        }
    except Exception as e:
        logger.error(f"Error seeding database: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

