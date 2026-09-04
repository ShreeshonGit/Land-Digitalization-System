"""CTC Decoder for Kaithi CRNN model outputs."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import torch

from kaithi_drishyam.recognition.charset import (
    BLANK_IDX,
    IDX_TO_CHAR,
)
from kaithi_drishyam.recognition.models import RecognitionResult


class CTCDecoder:
    """Decodes CRNN logits/probabilities into Kaithi text with confidence scores.

    Implements:
    - Best path (greedy) decoding with CTC blank collapsing
    - Per-character confidence extraction
    - Character position estimation across sequence timesteps
    - Low-confidence region detection (< confidence_threshold)
    """

    def __init__(self, confidence_threshold: float = 0.7, blank_idx: int = BLANK_IDX):
        """Initialize the CTC decoder.

        Args:
            confidence_threshold: Threshold below which character regions are flagged.
            blank_idx: Index of CTC blank symbol (default 0).
        """
        self.confidence_threshold = confidence_threshold
        self.blank_idx = blank_idx

    def decode_greedy(
        self,
        log_probs: torch.Tensor | np.ndarray,
        image_width: int | None = None,
    ) -> RecognitionResult:
        """Perform greedy decoding on sequence log-probabilities.

        Args:
            log_probs: Tensor or array of shape (T, C) representing log-probabilities
                       or softmax outputs over timesteps T and classes C.
            image_width: Optional original cropped image width to map time frames
                         to pixel coordinates.

        Returns:
            RecognitionResult with text, confidence scores, and positions.
        """
        if isinstance(log_probs, torch.Tensor):
            probs = torch.softmax(log_probs, dim=-1).detach().cpu().numpy()
        else:
            # Assume log-probs or raw logits
            e_x = np.exp(log_probs - np.max(log_probs, axis=-1, keepdims=True))
            probs = e_x / np.sum(e_x, axis=-1, keepdims=True)

        timesteps, num_classes = probs.shape
        best_indices = np.argmax(probs, axis=-1)
        best_probs = np.max(probs, axis=-1)

        recognized_chars: list[str] = []
        confidences: list[float] = []
        positions: list[tuple[int, int]] = []
        low_confidence_regions: list[tuple[int, int]] = []

        scale = (float(image_width) / float(timesteps)) if image_width else 1.0

        prev_idx = self.blank_idx
        char_start_t = 0

        for t in range(timesteps):
            curr_idx = int(best_indices[t])
            curr_prob = float(best_probs[t])

            if curr_idx != self.blank_idx:
                if curr_idx != prev_idx:
                    # New distinct character found
                    char_str = IDX_TO_CHAR.get(curr_idx, "")
                    if char_str:
                        recognized_chars.append(char_str)
                        confidences.append(curr_prob)
                        x_start = int(t * scale)
                        x_end = int((t + 1) * scale)
                        positions.append((x_start, x_end))

                        if curr_prob < self.confidence_threshold:
                            low_confidence_regions.append((x_start, x_end))
                else:
                    # Repeated token in contiguous sequence: update confidence with max
                    if confidences:
                        confidences[-1] = max(confidences[-1], curr_prob)
                        if positions:
                            x_start, _ = positions[-1]
                            x_end = int((t + 1) * scale)
                            positions[-1] = (x_start, x_end)
                            if (
                                confidences[-1] < self.confidence_threshold
                                and (x_start, x_end) not in low_confidence_regions
                            ):
                                low_confidence_regions.append((x_start, x_end))

            prev_idx = curr_idx

        kaithi_text = "".join(recognized_chars)
        return RecognitionResult(
            kaithi_text=kaithi_text,
            confidence_scores=confidences,
            character_positions=positions,
            low_confidence_regions=low_confidence_regions,
        )

    def decode_batch(
        self,
        batch_log_probs: torch.Tensor,
        image_widths: list[int] | None = None,
    ) -> list[RecognitionResult]:
        """Decode a batch of sequences.

        Args:
            batch_log_probs: Tensor of shape (B, T, C) or (T, B, C).
            image_widths: Optional list of image widths for each item in batch.

        Returns:
            List of RecognitionResult objects.
        """
        # Ensure (B, T, C) shape
        if batch_log_probs.dim() == 3 and batch_log_probs.shape[1] < batch_log_probs.shape[0]:
            # Likely (T, B, C), transpose to (B, T, C)
            batch_log_probs = batch_log_probs.transpose(0, 1)

        batch_size = batch_log_probs.shape[0]
        results = []
        for b in range(batch_size):
            w = image_widths[b] if image_widths and b < len(image_widths) else None
            result = self.decode_greedy(batch_log_probs[b], image_width=w)
            results.append(result)
        return results
