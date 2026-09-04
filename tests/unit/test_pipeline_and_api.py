"""Unit tests for DocumentPipeline, FastAPI Server, and Exporter."""

import pytest
import numpy as np
import cv2
from pathlib import Path
from fastapi.testclient import TestClient

from kaithi_drishyam.pipeline import DocumentPipeline, DocumentResult
from kaithi_drishyam.api.main import app
from kaithi_drishyam.web.exporter import DocumentExporter
from kaithi_drishyam.recognition import SyntheticDataGenerator


@pytest.fixture
def sample_synthetic_document() -> np.ndarray:
    """Generate a clean synthetic page with two text lines."""
    generator = SyntheticDataGenerator()
    _, img1 = generator.generate_random_kaithi_sample()
    _, img2 = generator.generate_random_kaithi_sample()

    # Stack lines vertically onto a document canvas with margins
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas_w = max(w1, w2) + 60
    canvas_h = h1 + h2 + 80

    doc = np.ones((canvas_h, canvas_w), dtype=np.uint8) * 255
    doc[20 : 20 + h1, 30 : 30 + w1] = img1
    doc[40 + h1 : 40 + h1 + h2, 30 : 30 + w2] = img2
    return doc


class TestDocumentPipeline:
    """Test full pipeline wiring."""

    def test_end_to_end_pipeline_execution(self, sample_synthetic_document):
        pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
        result = pipeline.process(sample_synthetic_document)

        assert isinstance(result, DocumentResult)
        assert len(result.processed_lines) >= 1
        assert len(result.recognition_results) == len(result.processed_lines)
        assert isinstance(result.final_text, str)
        assert result.processing_time > 0.0


class TestAPIEndpoints:
    """Test FastAPI /health and /process endpoints."""

    def test_health_endpoint(self):
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "kaithi-drishyam"

    def test_process_document_endpoint(self, sample_synthetic_document):
        client = TestClient(app)
        # Encode image to png bytes
        _, buf = cv2.imencode(".png", sample_synthetic_document)
        files = {"file": ("test_doc.png", buf.tobytes(), "image/png")}

        response = client.post("/process", files=files)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["detected_lines_count"] >= 1
        assert "devanagari_text" in data
        assert "modern_hindi_text" in data


class TestDocumentExporter:
    """Test PDF and DOCX generation."""

    def test_export_docx_and_pdf(self, sample_synthetic_document, tmp_path):
        pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
        result = pipeline.process(sample_synthetic_document)

        docx_path = tmp_path / "report.docx"
        pdf_path = tmp_path / "report.pdf"

        DocumentExporter.export_docx(result, docx_path)
        DocumentExporter.export_pdf(result, pdf_path)

        assert docx_path.exists()
        assert docx_path.stat().st_size > 0
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0
