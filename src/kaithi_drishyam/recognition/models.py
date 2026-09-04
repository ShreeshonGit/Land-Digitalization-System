"""Data models for Kaithi recognition module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class RecognitionResult:
    """Represents the recognition output for a text line.

    Attributes:
        kaithi_text: Recognized text string in Kaithi script.
        confidence_scores: Per-character confidence scores (0.0 to 1.0).
        character_positions: Bounding/segment positions (x_start, x_end) for each character.
        low_confidence_regions: Regions (x_start, x_end) flagged below confidence threshold.
        average_confidence: Overall average confidence score for the line.
    """

    kaithi_text: str
    confidence_scores: list[float] = field(default_factory=list)
    character_positions: list[tuple[int, int]] = field(default_factory=list)
    low_confidence_regions: list[tuple[int, int]] = field(default_factory=list)
    average_confidence: float = 0.0

    def __post_init__(self) -> None:
        """Calculate average confidence if not explicitly set."""
        if not self.average_confidence and self.confidence_scores:
            self.average_confidence = float(
                sum(self.confidence_scores) / len(self.confidence_scores)
            )


@dataclass
class BatchRecognitionResult:
    """Represents recognition results for multiple text lines."""

    results: list[RecognitionResult] = field(default_factory=list)
    total_processing_time: float = 0.0

    @property
    def full_text(self) -> str:
        """Get combined Kaithi text across all lines preserving linebreaks."""
        return "\n".join(r.kaithi_text for r in self.results)

    @property
    def average_confidence(self) -> float:
        """Get mean confidence across all lines."""
        if not self.results:
            return 0.0
        return sum(r.average_confidence for r in self.results) / len(self.results)
