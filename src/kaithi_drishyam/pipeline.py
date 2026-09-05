"""End-to-end document processing pipeline for Kaithi script OCR and modernization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any, Optional
import time

import cv2
import numpy as np
from loguru import logger

from kaithi_drishyam.config import settings
from kaithi_drishyam.document_io import LoadedDocument, load_document
from kaithi_drishyam.preprocessing import DocumentProcessor, ProcessedImage
from kaithi_drishyam.segmentation import SegmentationEngine, TextLine
from kaithi_drishyam.recognition import MultilingualOCR, MultilingualOCRError, RecognitionResult
from kaithi_drishyam.transliteration import TransliterationService, TransliterationResult
from kaithi_drishyam.utils.metrics import calculate_cer, calculate_wer


@dataclass
class DocumentResult:
    """Represents the complete end-to-end processing result for a document image.

    Attributes:
        original_image_path: Path or identifier of the source image.
        processed_lines: Detected and segmented text lines.
        recognition_results: Per-line OCR recognition outputs.
        transliteration_result: Script transliteration and modernized Hindi output.
        final_text: Final modernized Hindi text string.
        processing_time: Total time taken in seconds.
        accuracy_metrics: Optional evaluation metrics (CER, WER, confidence).
    """

    original_image_path: str
    processed_lines: list[TextLine]
    recognition_results: list[RecognitionResult]
    transliteration_result: TransliterationResult
    final_text: str
    processing_time: float
    accuracy_metrics: dict[str, float] = field(default_factory=dict)
    source_language_mode: str = "kaithi"
    page_count: int = 1
    processed_image: Optional[ProcessedImage] = None


class DocumentPipeline:
    """Wires together:
    Preprocessing -> Text Line Segmentation -> CRNN Recognition ->
    Transliteration -> Legal Glossary -> Contextual Correction -> Modern Hindi.
    """

    def __init__(
        self,
        processor: DocumentProcessor | None = None,
        segmenter: SegmentationEngine | None = None,
        recognizer: object | None = None,
        multilingual_recognizer: MultilingualOCR | None = None,
        transliteration_service: TransliterationService | None = None,
        use_gpu: bool = True,
        use_bhashini_denoiser: bool = False,
    ):
        self.processor = processor or DocumentProcessor(use_bhashini_denoiser=use_bhashini_denoiser)
        self.segmenter = segmenter or SegmentationEngine()
        self.transliteration_service = transliteration_service or TransliterationService()

        self.use_gpu = use_gpu
        self.device = "cpu"
        self.recognizer = recognizer
        self.multilingual_recognizer = multilingual_recognizer or MultilingualOCR()

    def process(
        self,
        image: Union[np.ndarray, str, Path, LoadedDocument],
        ground_truth_text: str | None = None,
        apply_deskew: bool = True,
        apply_denoising: bool = True,
        apply_modernization: bool = True,
        language_mode: str = "kaithi",
    ) -> DocumentResult:
        """Run the end-to-end processing pipeline on a document image.

        Args:
            image: Document image as numpy array or filepath.
            ground_truth_text: Optional ground truth reference to compute CER/WER.
            apply_deskew: Whether to deskew during preprocessing.
            apply_denoising: Whether to denoise.
            apply_modernization: Whether to apply legal phrase modernization.
            language_mode: "kaithi", "multilingual", or "auto".

        Returns:
            DocumentResult containing all intermediate outputs and final text.
        """
        start_time = time.time()
        image_path_str = str(image) if isinstance(image, (str, Path)) else "in-memory"

        logger.info(f"Starting pipeline on document: {image_path_str}")
        if isinstance(image, LoadedDocument):
            loaded = image
        elif isinstance(image, (str, Path)):
            loaded = load_document(image)
        else:
            loaded = LoadedDocument(image_path_str, [image], "image")

        if language_mode not in {"kaithi", "multilingual", "auto"}:
            raise ValueError("language_mode must be one of: kaithi, multilingual, auto")

        all_lines: list[TextLine] = []
        recognition_results: list[RecognitionResult] = []
        page_texts: list[str] = []
        last_processed_img: Optional[ProcessedImage] = None

        for page_index, page_image in enumerate(loaded.pages):
            page_result = self._process_page(
                page_image,
                page_index=page_index,
                apply_deskew=apply_deskew,
                apply_denoising=apply_denoising,
                apply_modernization=apply_modernization,
                language_mode=language_mode,
            )
            all_lines.extend(page_result["text_lines"])
            recognition_results.extend(page_result["recognition_results"])
            page_texts.append(page_result["raw_text"])
            if "processed_image" in page_result:
                last_processed_img = page_result["processed_image"]

        full_text = "\n\n".join(page_texts).strip()
        resolved_mode = self._resolve_language_mode(language_mode, full_text)
        if resolved_mode == "kaithi":
            trans_result = self.transliteration_service.process_text(
                kaithi_text=full_text,
                apply_correction=True,
                apply_modernization=apply_modernization,
                preserve_nouns=True,
            )
            final_text = trans_result.modern_hindi_text or trans_result.devanagari_text
        else:
            trans_result = TransliterationResult(
                devanagari_text=full_text,
                modern_hindi_text=full_text,
            )
            final_text = full_text

        elapsed = time.time() - start_time
        all_confidences = [
            conf
            for r in recognition_results
            for conf in r.confidence_scores
        ]
        metrics: dict[str, float] = {
            "mean_confidence": (
                sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
            ),
            "processing_time_sec": elapsed,
        }

        if ground_truth_text:
            metrics["cer"] = calculate_cer(ground_truth_text, final_text)
            metrics["wer"] = calculate_wer(ground_truth_text, final_text)

        logger.info(
            f"Pipeline finished in {elapsed:.2f}s with mean confidence "
            f"{metrics['mean_confidence']:.3f}"
        )

        return DocumentResult(
            original_image_path=loaded.source,
            processed_lines=all_lines,
            recognition_results=recognition_results,
            transliteration_result=trans_result,
            final_text=final_text,
            processing_time=elapsed,
            accuracy_metrics=metrics,
            source_language_mode=resolved_mode,
            page_count=len(loaded.pages),
            processed_image=last_processed_img,
        )

    def _process_page(
        self,
        image: np.ndarray,
        page_index: int,
        apply_deskew: bool,
        apply_denoising: bool,
        apply_modernization: bool,
        language_mode: str,
    ) -> dict[str, Any]:
        """Run OCR on a single page image."""
        if language_mode in {"multilingual", "auto"}:
            try:
                multilingual_result = self.multilingual_recognizer.recognize_page(image)
                if multilingual_result.kaithi_text or language_mode == "multilingual":
                    h, w = image.shape[:2]
                    line = TextLine(
                        bounding_box=(0, 0, w, h),
                        cropped_image=image,
                        reading_order=page_index,
                        confidence_score=multilingual_result.average_confidence,
                    )
                    return {
                        "text_lines": [line],
                        "recognition_results": [multilingual_result],
                        "raw_text": multilingual_result.kaithi_text,
                    }
            except MultilingualOCRError as exc:
                if language_mode == "multilingual":
                    raise
                logger.warning(f"Multilingual OCR unavailable, falling back to Kaithi CRNN: {exc}")



        # 1. Preprocessing
        processed_img = self.processor.preprocess_image(
            image=image,
            apply_deskew=apply_deskew,
            apply_binarization=True,
            apply_denoising=apply_denoising,
        )

        # 2. Text Line Segmentation
        text_lines = self.segmenter.detect_text_lines(processed_img)
        logger.info(f"Detected {len(text_lines)} text lines in document.")

        raw_kaithi_lines: list[str] = []

        # 3. Recognition (Line-by-line or batch)
        if text_lines:
            # Batch process text line crops
            line_crops = [line.cropped_image for line in text_lines]
            recognition_results = self._recognize_line_crops(line_crops)
            raw_kaithi_lines = [r.kaithi_text for r in recognition_results]
        else:
            # Fallback if no lines detected: treat whole image as single crop
            h, w = processed_img.image.shape[:2]
            dummy_line = TextLine(
                bounding_box=(0, 0, w, h),
                cropped_image=processed_img.image,
                reading_order=0,
            )
            text_lines = [dummy_line]
            recognition_results = self._recognize_line_crops([processed_img.image])
            raw_kaithi_lines = [r.kaithi_text for r in recognition_results]

        full_kaithi_text = "\n".join(raw_kaithi_lines)
        return {
            "text_lines": text_lines,
            "recognition_results": recognition_results,
            "raw_text": full_kaithi_text,
            "processed_image": processed_img,
        }

    def _resolve_language_mode(self, requested_mode: str, recognized_text: str) -> str:
        """Resolve auto mode based on recognized output."""
        if requested_mode != "auto":
            return requested_mode
        has_latin = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in recognized_text)
        has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in recognized_text)
        return "multilingual" if has_latin or has_devanagari else "kaithi"

    def _recognize_line_crops(self, crops: list[np.ndarray]) -> list[RecognitionResult]:
        """Prepares line crops and passes them through KaithiCRNN."""
        results: list[RecognitionResult] = []

        for crop in crops:
            if crop is None or crop.size == 0:
                results.append(RecognitionResult(kaithi_text="", confidence_scores=[]))
                continue

            h, w = crop.shape[:2]
            # Resize height to 32 preserving aspect ratio
            target_h = 32
            target_w = max(32, int(w * (target_h / float(max(1, h)))))
            resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

            recognizer = self._get_kaithi_recognizer()
            import torch

            tensor = torch.from_numpy(resized).float() / 255.0
            tensor = tensor.unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, 32, W)

            rec_res = recognizer.recognize(tensor, image_widths=[target_w])[0]
            results.append(rec_res)

        return results

    def _get_kaithi_recognizer(self) -> object:
        """Lazy-load the Torch CRNN only when the Kaithi OCR path is used."""
        if self.recognizer is not None:
            return self.recognizer

        try:
            import torch
            from kaithi_drishyam.recognition import KaithiCRNN
        except ImportError as exc:
            raise RuntimeError(
                "Kaithi OCR requires PyTorch. Install dependencies with "
                "`python -m pip install -e .` in a CPython environment with Torch wheels."
            ) from exc

        self.device = "cuda:0" if self.use_gpu and torch.cuda.is_available() else "cpu"
        self.recognizer = KaithiCRNN()
        
        # Check for trained baseline/alphabet checkpoints
        for candidate_path in [
            settings.get_data_path("checkpoints/kaithi_crnn_baseline.pt"),
            settings.get_data_path("checkpoints/kaithi_crnn_alphabets.pt"),
            settings.get_data_path("checkpoints/kaithi_crnn_best.pt"),
            Path("models/checkpoints/kaithi_crnn_baseline.pt"),
            Path("models/checkpoints/kaithi_crnn_alphabets.pt"),
            Path("models/checkpoints/kaithi_crnn_best.pt"),
        ]:
            if Path(candidate_path).exists():
                try:
                    ckpt = torch.load(candidate_path, map_location=self.device)
                    state_dict = ckpt.get("model_state_dict", ckpt)
                    self.recognizer.load_state_dict(state_dict, strict=False)
                    logger.info(f"Loaded trained Kaithi CRNN checkpoint from: {candidate_path}")
                    break
                except Exception as exc:
                    logger.warning(f"Could not load checkpoint from {candidate_path}: {exc}")

        self.recognizer.to(self.device)
        self.recognizer.eval()
        return self.recognizer

