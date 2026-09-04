"""Transliteration and modernization module for Kaithi script land records."""

from kaithi_drishyam.transliteration.models import TransliterationResult
from kaithi_drishyam.transliteration.mapper import (
    KaithiDevanagariMapper,
    KAITHI_TO_DEVANAGARI_MAP,
    DEVANAGARI_TO_KAITHI_MAP,
)
from kaithi_drishyam.transliteration.glossary import LegalGlossary, GlossaryEntry
from kaithi_drishyam.transliteration.lm_corrector import LanguageModelCorrector
from kaithi_drishyam.transliteration.modernizer import ModernizationEngine
from kaithi_drishyam.transliteration.service import TransliterationService

__all__ = [
    "TransliterationResult",
    "KaithiDevanagariMapper",
    "KAITHI_TO_DEVANAGARI_MAP",
    "DEVANAGARI_TO_KAITHI_MAP",
    "LegalGlossary",
    "GlossaryEntry",
    "LanguageModelCorrector",
    "ModernizationEngine",
    "TransliterationService",
]
