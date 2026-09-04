"""TransliterationService combining character mapping, glossary, LM correction, and modernization."""

from __future__ import annotations

from typing import Optional
from loguru import logger

from kaithi_drishyam.transliteration.models import TransliterationResult
from kaithi_drishyam.transliteration.mapper import KaithiDevanagariMapper
from kaithi_drishyam.transliteration.glossary import LegalGlossary
from kaithi_drishyam.transliteration.lm_corrector import LanguageModelCorrector
from kaithi_drishyam.transliteration.modernizer import ModernizationEngine


class TransliterationService:
    """End-to-end service for Kaithi script transliteration and modernization.

    Pipeline:
    1. Kaithi -> Devanagari Unicode character transliteration
    2. Statistical/KenLM contextual error correction
    3. Legal terminology and archaic phrasing modernization
    4. Proper noun and entity preservation
    5. Document structure and newline retention
    """

    def __init__(
        self,
        mapper: KaithiDevanagariMapper | None = None,
        glossary: LegalGlossary | None = None,
        corrector: LanguageModelCorrector | None = None,
        modernizer: ModernizationEngine | None = None,
        use_bhashini_nmt: bool = False,
    ):
        self.mapper = mapper or KaithiDevanagariMapper()
        self.glossary = glossary or LegalGlossary()
        self.corrector = corrector or LanguageModelCorrector()
        self.modernizer = modernizer or ModernizationEngine(
            use_bhashini=use_bhashini_nmt, glossary=self.glossary
        )

    def process_text(
        self,
        kaithi_text: str,
        apply_correction: bool = True,
        apply_modernization: bool = True,
        preserve_nouns: bool = True,
    ) -> TransliterationResult:
        """Process Kaithi text through the full transliteration and modernization pipeline.

        Args:
            kaithi_text: Input recognized text in Kaithi script.
            apply_correction: Whether to run statistical LM error correction.
            apply_modernization: Whether to translate archaic terms to modern equivalents.
            preserve_nouns: Whether to keep proper nouns and plot IDs unchanged.

        Returns:
            TransliterationResult with Devanagari, modern Hindi, and metadata.
        """
        if not kaithi_text:
            return TransliterationResult(
                devanagari_text="",
                modern_hindi_text="",
            )

        # Step 1: Character-level transliteration (preserves structure and newlines)
        devanagari_text = self.mapper.kaithi_to_devanagari(kaithi_text)

        # Step 2: Contextual LM error correction
        lm_corrections = []
        if apply_correction:
            # Process line by line to keep formatting
            lines = devanagari_text.split("\n")
            corrected_lines = []
            for line in lines:
                c_line, logs = self.corrector.correct_ocr_errors(line)
                corrected_lines.append(c_line)
                lm_corrections.extend(logs)
            devanagari_text = "\n".join(corrected_lines)

        # Step 3: Legal modernization and proper noun preservation
        if apply_modernization:
            (
                modern_text,
                legal_mappings,
                alternatives,
                preserved_entities,
            ) = self.modernizer.modernize_text(devanagari_text, preserve_nouns=preserve_nouns)
        else:
            modern_text = devanagari_text
            legal_mappings = {}
            alternatives = {}
            preserved_entities = []

        return TransliterationResult(
            devanagari_text=devanagari_text,
            modern_hindi_text=modern_text,
            legal_term_mappings=legal_mappings,
            language_model_corrections=lm_corrections,
            alternative_interpretations=alternatives,
            preserved_entities=preserved_entities,
        )
