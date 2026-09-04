"""Document input loading for raster images and PDF files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from kaithi_drishyam.config import settings


class DocumentLoadError(ValueError):
    """Raised when a document cannot be loaded for OCR."""


@dataclass
class LoadedDocument:
    """A document normalized to one or more page images."""

    source: str
    pages: list[np.ndarray]
    file_type: str


SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SUPPORTED_DOCUMENT_FORMATS = SUPPORTED_IMAGE_FORMATS | {".pdf"}


def load_document(path: str | Path) -> LoadedDocument:
    """Load an image or PDF document into OpenCV-compatible page images."""
    file_path = Path(path)
    if not file_path.exists():
        raise DocumentLoadError(f"Document file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_FORMATS:
        raise DocumentLoadError(
            f"Unsupported document format: {suffix}. "
            f"Supported formats: {sorted(SUPPORTED_DOCUMENT_FORMATS)}"
        )

    file_size_mb = file_path.stat().st_size / (1024 * 1024)
    if file_size_mb > settings.max_image_size_mb:
        raise DocumentLoadError(
            f"Document file too large: {file_size_mb:.1f}MB. "
            f"Maximum allowed: {settings.max_image_size_mb}MB"
        )

    if suffix == ".pdf":
        return LoadedDocument(str(file_path), _load_pdf_pages(file_path), "pdf")

    image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if image is None:
        raise DocumentLoadError(f"Failed to load image: {file_path}")
    return LoadedDocument(str(file_path), [image], suffix.lstrip("."))


def decode_uploaded_document(filename: str, content: bytes) -> LoadedDocument:
    """Decode an uploaded image or PDF into page images."""
    suffix = Path(filename or "document").suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_FORMATS:
        raise DocumentLoadError(
            f"Unsupported document format: {suffix}. "
            f"Supported formats: {sorted(SUPPORTED_DOCUMENT_FORMATS)}"
        )

    file_size_mb = len(content) / (1024 * 1024)
    if file_size_mb > settings.max_image_size_mb:
        raise DocumentLoadError(
            f"Document file too large: {file_size_mb:.1f}MB. "
            f"Maximum allowed: {settings.max_image_size_mb}MB"
        )

    if suffix == ".pdf":
        return LoadedDocument(filename or "uploaded.pdf", _decode_pdf_pages(content), "pdf")

    nparr = np.frombuffer(content, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise DocumentLoadError("Could not decode image file.")
    return LoadedDocument(filename or "uploaded-image", [image], suffix.lstrip("."))


def _load_pdf_pages(path: Path) -> list[np.ndarray]:
    try:
        import fitz
    except ImportError as exc:
        raise DocumentLoadError(
            "PDF input requires PyMuPDF. Install project dependencies with "
            "`python -m pip install -e .`."
        ) from exc

    try:
        with fitz.open(path) as pdf:
            return [_render_pdf_page(page) for page in pdf]
    except Exception as exc:
        raise DocumentLoadError(f"Failed to load PDF: {path}") from exc


def _decode_pdf_pages(content: bytes) -> list[np.ndarray]:
    try:
        import fitz
    except ImportError as exc:
        raise DocumentLoadError(
            "PDF input requires PyMuPDF. Install project dependencies with "
            "`python -m pip install -e .`."
        ) from exc

    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            return [_render_pdf_page(page) for page in pdf]
    except Exception as exc:
        raise DocumentLoadError("Could not decode PDF file.") from exc


def _render_pdf_page(page: object, zoom: float = 2.0) -> np.ndarray:
    import fitz

    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
