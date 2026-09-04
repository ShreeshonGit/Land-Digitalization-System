"""Tests for document input formats and multilingual OCR routing."""

from __future__ import annotations

import numpy as np
import pytest

from kaithi_drishyam.document_io import SUPPORTED_DOCUMENT_FORMATS, LoadedDocument
from kaithi_drishyam.pipeline import DocumentPipeline
from kaithi_drishyam.recognition import RecognitionResult


class FakeMultilingualOCR:
    def recognize_page(self, image: np.ndarray) -> RecognitionResult:
        return RecognitionResult(
            kaithi_text="Owner Name: Sunil Tiwari Survey No: 6797",
            confidence_scores=[0.91, 0.88, 0.9],
        )


def test_pdf_is_supported_document_format() -> None:
    assert ".pdf" in SUPPORTED_DOCUMENT_FORMATS
    assert ".png" in SUPPORTED_DOCUMENT_FORMATS
    assert ".tiff" in SUPPORTED_DOCUMENT_FORMATS


def test_auto_mode_uses_multilingual_text_without_transliteration() -> None:
    image = np.ones((32, 128, 3), dtype=np.uint8) * 255
    loaded = LoadedDocument(source="sample.png", pages=[image], file_type="png")
    pipeline = DocumentPipeline(use_gpu=False, multilingual_recognizer=FakeMultilingualOCR())

    result = pipeline.process(loaded, language_mode="auto")

    assert result.source_language_mode == "multilingual"
    assert result.page_count == 1
    assert "Owner Name" in result.final_text


def test_invalid_language_mode_is_rejected() -> None:
    image = np.ones((32, 128, 3), dtype=np.uint8) * 255
    pipeline = DocumentPipeline(use_gpu=False, multilingual_recognizer=FakeMultilingualOCR())

    with pytest.raises(ValueError, match="language_mode"):
        pipeline.process(image, language_mode="unknown")
