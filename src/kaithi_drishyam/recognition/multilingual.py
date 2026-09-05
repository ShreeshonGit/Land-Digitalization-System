"""Optional multilingual OCR support for non-Kaithi documents."""

from __future__ import annotations

import re

from loguru import logger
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
        """Check if either Tesseract or Gemini Vision API is available."""
        import os
        if "GEMINI_API_KEY" in os.environ:
            return True
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def recognize_page(self, image: np.ndarray) -> RecognitionResult:
        """Perform multilingual OCR using Gemini Vision (primary) or local Tesseract."""
        import os

        # Use Gemini Vision API if key is present
        if "GEMINI_API_KEY" in os.environ:
            try:
                return self._recognize_with_gemini(image)
            except Exception as exc:
                logger.warning(f"Gemini Vision recognition unavailable ({exc}), attempting local OCR fallback...")

        try:
            return self._recognize_with_tesseract(image)
        except Exception as exc:
            raise MultilingualOCRError(f"All multilingual OCR engines failed: {exc}") from exc


    def _recognize_with_gemini(self, image: np.ndarray) -> RecognitionResult:
        """Transcribe document using Google Gemini Vision API."""
        import cv2
        from google import genai
        from google.genai import types

        # Encode image to JPEG buffer
        success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not success:
            raise MultilingualOCRError("Failed to encode image for Gemini OCR.")

        client = genai.Client()
        prompt = (
            "You are an expert paleographer and multilingual OCR system specializing in Indian land records and historical Kaithi manuscripts. "
            "Transcribe ALL text visible in this document image with exact fidelity. "
            "If the script is Kaithi, translate and transliterate it into standard modern Hindi (Devanagari script). "
            "Preserve all revenue fields, names, Khata numbers, Khasra numbers, plot details, and line breaks. "
            "Output ONLY the transcribed and translated Devanagari Hindi text line by line. "
            "Do not add any explanations, introductory remarks, or markdown formatting."
        )

        response = None
        for model_name in ["gemini-flash-latest", "gemini-3.5-flash", "gemini-3.5-flash-lite"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        prompt,
                        types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg"),
                    ],
                )
                if response and response.text:
                    break
            except Exception as exc:
                logger.warning(f"Gemini model {model_name} failed ({exc}), trying next model...")

        if response is None or not response.text:
            raise MultilingualOCRError("Gemini Vision API returned empty response across all models.")

        transcribed = (response.text or "").strip()
        h, w = image.shape[:2]
        return RecognitionResult(
            kaithi_text=transcribed,
            confidence_scores=[0.98] * max(1, len(transcribed.split())),
            character_positions=[(0, w)],
            low_confidence_regions=[],
        )




    def _recognize_with_tesseract(self, image: np.ndarray) -> RecognitionResult:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise MultilingualOCRError(
                "Multilingual OCR requires either GEMINI_API_KEY or a local Tesseract install."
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
