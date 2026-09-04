"""End-to-end document processing pipeline for Kaithi script OCR and modernization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any, Optional
import time

import cv2
import numpy as np
import torch
from loguru import logger

from kaithi_drishyam.config import settings
from kaithi_drishyam.preprocessing import DocumentProcessor, ProcessedImage
from kaithi_drishyam.segmentation import SegmentationEngine, TextLine
from kaithi_drishyam.recognition import KaithiCRNN, RecognitionResult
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


class DocumentPipeline:
    """Wires together:
    Preprocessing -> Text Line Segmentation -> CRNN Recognition ->
    Transliteration -> Legal Glossary -> Contextual Correction -> Modern Hindi.
    """

    def __init__(
        self,
        processor: DocumentProcessor | None = None,
        segmenter: SegmentationEngine | None = None,
        recognizer: KaithiCRNN | None = None,
        transliteration_service: TransliterationService | None = None,
        use_gpu: bool = True,
        use_bhashini_denoiser: bool = False,
    ):
        self.processor = processor or DocumentProcessor(use_bhashini_denoiser=use_bhashini_denoiser)
        self.segmenter = segmenter or SegmentationEngine()
        self.transliteration_service = transliteration_service or TransliterationService()

        # Initialize CRNN model
        self.device = "cuda:0" if use_gpu and torch.cuda.is_available() else "cpu"
        if recognizer is not None:
            self.recognizer = recognizer
        else:
            self.recognizer = KaithiCRNN()
        self.recognizer.to(self.device)
        self.recognizer.eval()

    def process(
        self,
        image: Union[np.ndarray, str, Path],
        ground_truth_text: str | None = None,
        apply_deskew: bool = True,
        apply_denoising: bool = True,
        apply_modernization: bool = True,
    ) -> DocumentResult:
        """Run the end-to-end processing pipeline on a document image.

        Args:
            image: Document image as numpy array or filepath.
            ground_truth_text: Optional ground truth reference to compute CER/WER.
            apply_deskew: Whether to deskew during preprocessing.
            apply_denoising: Whether to denoise.
            apply_modernization: Whether to apply legal phrase modernization.

        Returns:
            DocumentResult containing all intermediate outputs and final text.
        """
        start_time = time.time()
        image_path_str = str(image) if isinstance(image, (str, Path)) else "in-memory"

        logger.info(f"Starting pipeline on document: {image_path_str}")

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

        recognition_results: list[RecognitionResult] = []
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
            dummy_line = TextLine(bounding_box=(0, 0, w, h), cropped_image=processed_img.image, reading_order=0)
            text_lines = [dummy_line]
            recognition_results = self._recognize_line_crops([processed_img.image])
            raw_kaithi_lines = [r.kaithi_text for r in recognition_results]

        full_kaithi_text = "\n".join(raw_kaithi_lines)

        # 4. Transliteration & Modernization
        trans_result = self.transliteration_service.process_text(
            kaithi_text=full_kaithi_text,
            apply_correction=True,
            apply_modernization=apply_modernization,
            preserve_nouns=True,
        )

        elapsed = time.time() - start_time
        final_text = trans_result.modern_hindi_text or trans_result.devanagari_text

        # Compute metrics
        metrics: dict[str, float] = {}
        all_confidences = [
            conf
            for r in recognition_results
            for conf in r.confidence_scores
        ]
        metrics["mean_confidence"] = (
            sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
        )
        metrics["processing_time_sec"] = elapsed

        if ground_truth_text:
            metrics["cer"] = calculate_cer(ground_truth_text, final_text)
            metrics["wer"] = calculate_wer(ground_truth_text, final_text)

        logger.info(f"Pipeline finished in {elapsed:.2f}s with mean confidence {metrics['mean_confidence']:.3f}")

        return DocumentResult(
            original_image_path=image_path_str,
            processed_lines=text_lines,
            recognition_results=recognition_results,
            transliteration_result=trans_result,
            final_text=final_text,
            processing_time=elapsed,
            accuracy_metrics=metrics,
        )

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

            tensor = torch.from_numpy(resized).float() / 255.0
            tensor = tensor.unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, 32, W)

            rec_res = self.recognizer.recognize(tensor, image_widths=[target_w])[0]
            results.append(rec_res)

        return results
