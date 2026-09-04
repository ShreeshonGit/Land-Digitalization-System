"""Data models for transliteration and modernization module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TransliterationResult:
    """Represents the output of the transliteration and modernization pipeline.

    Attributes:
        devanagari_text: Direct transliteration of Kaithi characters into Devanagari script.
        modern_hindi_text: Modernized Hindi text with legal terminology and syntax updated.
        legal_term_mappings: Dictionary of historical term to modern equivalent mappings used.
        language_model_corrections: List of contextual error corrections performed.
        alternative_interpretations: Optional dictionary of terms with alternative valid readings.
        preserved_entities: List of detected proper nouns and geographical entities kept intact.
    """

    devanagari_text: str
    modern_hindi_text: str
    legal_term_mappings: dict[str, str] = field(default_factory=dict)
    language_model_corrections: list[str] = field(default_factory=list)
    alternative_interpretations: dict[str, list[str]] = field(default_factory=dict)
    preserved_entities: list[str] = field(default_factory=list)
