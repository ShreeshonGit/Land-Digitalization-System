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
