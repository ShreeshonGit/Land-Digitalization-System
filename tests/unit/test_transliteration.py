"""Unit tests for Phase 3: Transliteration & Modernization."""

import pytest

from kaithi_drishyam.transliteration import (
    TransliterationService,
    KaithiDevanagariMapper,
    LegalGlossary,
    LanguageModelCorrector,
    ModernizationEngine,
    TransliterationResult,
)


class TestKaithiDevanagariMapper:
    """Test character mapping, ligatures, and structure preservation."""

    def test_basic_character_mapping(self):
        mapper = KaithiDevanagariMapper()
        # Kaithi: "𑂍𑂰𑂅𑂟𑂲" (Kaithi)
        kaithi = "\U0001108D\U000110B0\U00011085\U0001109F\U000110B2"
        deva = mapper.kaithi_to_devanagari(kaithi)
        assert deva == "काइथी"

    def test_preserve_multiline_structure(self):
        mapper = KaithiDevanagariMapper()
        kaithi_multiline = "\U0001108D\n  \U0001108E\n\t\U0001108F"
        deva = mapper.kaithi_to_devanagari(kaithi_multiline)
        assert deva == "क\n  ख\n\tग"

    def test_reverse_roundtrip(self):
        mapper = KaithiDevanagariMapper()
        hindi = "कमल"
        kaithi = mapper.devanagari_to_kaithi(hindi)
        restored = mapper.kaithi_to_devanagari(kaithi)
        assert restored == hindi


class TestLegalGlossary:
    """Test revenue dictionary lookup and context mapping."""

    def test_exact_lookup(self):
        glossary = LegalGlossary()
        entry = glossary.map_term("खेसरा")
        assert entry is not None
        assert "भूखंड संख्या" in entry.modern_equivalent
        assert entry.context == "Survey & Settlement"

    def test_apply_glossary_to_sentence(self):
        glossary = LegalGlossary()
        sentence = "यह मौजा रामपुर का खेसरा नंबर ५ है।"
        updated, mappings, alts = glossary.apply_glossary(sentence)
        assert "ग्राम (गाँव)" in updated
        assert "भूखंड संख्या (प्लॉट नंबर)" in updated
        assert "मौजा" in mappings
        assert "खेसरा" in mappings


class TestModernizationAndProperNouns:
    """Test proper noun preservation and archaic phrase modernization."""

    def test_preserve_proper_nouns_and_plot_ids(self):
        engine = ModernizationEngine()
        text = "रैयत श्री रामेश्वर सिंह मौजा रामपुर खेसरा 452"
        modernized, _, _, preserved = engine.modernize_text(text, preserve_nouns=True)
        # Proper noun must be preserved untouched
        assert "श्री रामेश्वर" in modernized or "श्री रामेश्वर सिंह" in preserved
        # Plot ID must remain intact
        assert "खेसरा 452" in modernized or "452" in modernized

    def test_archaic_phrase_modernization(self):
        engine = ModernizationEngine()
        text = "हस्बुल हुक्म जमीन अलाहादा किया गया"
        modernized, mappings, _, _ = engine.modernize_text(text)
        assert "आदेशानुसार" in modernized
        assert "पृथक / अलग" in modernized


class TestTransliterationServicePipeline:
    """Test end-to-end TransliterationService workflow."""

    def test_full_pipeline_service(self):
        service = TransliterationService()
        # Kaithi: "𑂧𑂸𑂔𑂰" ("मौजा")
        kaithi_mauza = "\U000110A7\U000110B8\U00011094\U000110B0"
        result = service.process_text(kaithi_mauza)

        assert isinstance(result, TransliterationResult)
        assert result.devanagari_text == "मौजा"
        assert "ग्राम (गाँव)" in result.modern_hindi_text
        assert "मौजा" in result.legal_term_mappings
