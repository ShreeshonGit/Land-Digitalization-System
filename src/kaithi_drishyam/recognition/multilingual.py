"""Optional multilingual OCR support for non-Kaithi documents."""

from __future__ import annotations

import re

import numpy as np

from kaithi_drishyam.recognition.models import RecognitionResult


class MultilingualOCRError(RuntimeError):
    """Raised when the optional multilingual OCR backend is unavailable or fails."""


class MultilingualOCR:
    """Tesseract-backed OCR for Latin and Devanagari document text."""

    DEFAULT_LANGUAGES = "eng+hin"

    def __init__(self, languages: str = DEFAULT_LANGUAGES, min_confidence: float = 0.35):
        self.languages = languages
        self.min_confidence = min_confidence

    @staticmethod
    def is_available() -> bool:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def recognize_page(self, image: np.ndarray) -> RecognitionResult:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise MultilingualOCRError(
                "Multilingual OCR requires pytesseract and a local Tesseract install."
            ) from exc

        try:
            data = pytesseract.image_to_data(
                image,
                lang=self.languages,
                output_type=Output.DICT,
                config="--oem 1 --psm 6",
            )
        except Exception as exc:
            raise MultilingualOCRError(f"Tesseract OCR failed: {exc}") from exc

        words: list[str] = []
        confidences: list[float] = []
        positions: list[tuple[int, int]] = []
        for text, conf, left, width in zip(
            data.get("text", []),
            data.get("conf", []),
            data.get("left", []),
            data.get("width", []),
        ):
            clean = str(text).strip()
            if not clean:
                continue
            try:
                confidence = max(0.0, float(conf) / 100.0)
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence < self.min_confidence:
                continue
            words.append(clean)
            confidences.append(confidence)
            positions.append((int(left), int(left) + int(width)))

        return RecognitionResult(
            kaithi_text=_normalize_spacing(" ".join(words)),
            confidence_scores=confidences,
            character_positions=positions,
            low_confidence_regions=[
                pos for pos, conf in zip(positions, confidences) if conf < self.min_confidence
            ],
        )


def _normalize_spacing(text: str) -> str:
    text = re.sub(r"\s+([:;,.)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()
