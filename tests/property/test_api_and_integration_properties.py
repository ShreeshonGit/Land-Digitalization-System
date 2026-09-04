"""Property-based tests for API responses, Web export, and End-to-End integration.

Validates:
- Property 8: API Response Format and Error Handling (Requirements 8.1, 8.2, 8.3, 8.4)
- Property 11: Web Interface Download and Progress Features (Requirements 7.4, 7.5)
- End-to-end Integration (Requirement 11)
"""

import pytest
from pathlib import Path
import cv2
import numpy as np
from hypothesis import given, strategies as st, settings
from fastapi.testclient import TestClient

from kaithi_drishyam.api.main import app
from kaithi_drishyam.pipeline import DocumentPipeline, DocumentResult
from kaithi_drishyam.web.exporter import DocumentExporter


class TestAPIAndIntegrationProperties:
    """Property-based tests for API and document exports."""

    @settings(max_examples=15, deadline=None)
    @given(
        width=st.integers(min_value=60, max_value=200),
        height=st.integers(min_value=40, max_value=120),
    )
    def test_property_8_api_response_format(self, width: int, height: int):
        """Property 8: For any valid image, API returns HTTP 200 with required JSON fields."""
        client = TestClient(app)
        img = np.ones((height, width, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (10, 10), (width - 10, height - 10), (0, 0, 0), -1)

        _, buf = cv2.imencode(".png", img)
        response = client.post("/process", files={"file": ("test.png", buf.tobytes(), "image/png")})

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "detected_lines_count" in data
        assert "modern_hindi_text" in data
        assert "processing_time_sec" in data
        assert data["processing_time_sec"] >= 0.0

    @settings(max_examples=10, deadline=None)
    @given(
        invalid_ext=st.sampled_from([".txt", ".pdf", ".exe", ".bin", ".mp3"])
    )
    def test_property_8_api_invalid_format_rejection(self, invalid_ext: str):
        """Property 8: API returns HTTP 400 for unsupported file extensions."""
        client = TestClient(app)
        response = client.post("/process", files={"file": (f"test{invalid_ext}", b"dummy data", "application/octet-stream")})
        assert response.status_code == 400

    @settings(max_examples=10, deadline=None)
    @given(
        text_lines_count=st.integers(min_value=1, max_value=4)
    )
    def test_property_11_export_file_validity(self, text_lines_count: int):
        """Property 11: Exported DOCX and PDF documents are created with non-zero size."""
        import tempfile
        pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
        dummy_img = np.ones((100, 150), dtype=np.uint8) * 255
        result = pipeline.process(dummy_img)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            docx_file = tmp_path / f"test_{text_lines_count}.docx"
            pdf_file = tmp_path / f"test_{text_lines_count}.pdf"

            DocumentExporter.export_docx(result, docx_file)
            DocumentExporter.export_pdf(result, pdf_file)

            assert docx_file.exists() and docx_file.stat().st_size > 500
            assert pdf_file.exists() and pdf_file.stat().st_size > 500
