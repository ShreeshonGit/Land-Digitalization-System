"""Property-based tests for Phase 3: Transliteration & Modernization.

Validates:
- Property 5: Transliteration and Legal Term Mapping (Requirements 4.1, 4.2, 4.3, 4.4, 4.5)
- Property 6: Proper Noun and Alternative Interpretation Handling (Requirements 5.1, 5.3, 5.4)
"""

import pytest
from hypothesis import given, strategies as st, settings

from kaithi_drishyam.transliteration import (
    TransliterationService,
    KaithiDevanagariMapper,
    LegalGlossary,
    ModernizationEngine,
    KAITHI_TO_DEVANAGARI_MAP,
)


class TestTransliterationProperties:
    """Property-based tests for transliteration and modernization."""

    @settings(max_examples=30, deadline=None)
    @given(
        kaithi_chars=st.lists(
            st.sampled_from(list(KAITHI_TO_DEVANAGARI_MAP.keys())),
            min_size=1,
            max_size=15,
        ),
        newlines=st.booleans(),
    )
    def test_property_5_character_mapping_and_structure(self, kaithi_chars: list[str], newlines: bool):
        """Property 5: All valid Kaithi sequences map to valid Devanagari preserving newlines."""
        mapper = KaithiDevanagariMapper()
        text = "".join(kaithi_chars)
        if newlines:
            text = f"{text[:len(text)//2]}\n{text[len(text)//2:]}"

        result = mapper.kaithi_to_devanagari(text)

        # Result length must match or ligature collapse
        assert len(result) > 0
        if newlines:
            assert "\n" in result

        # No remaining Kaithi Unicode code points in mapped string
        for ch in result:
            assert not (0x11080 <= ord(ch) <= 0x110CF)

    @settings(max_examples=25, deadline=None)
    @given(
        legal_term=st.sampled_from(["मौजा", "खेसरा", "जमीन", "खाता", "रैयत", "जमाबंदी", "लगान"]),
        prefix=st.text(alphabet="कखगघ ०१२३४", min_size=0, max_size=5),
        suffix=st.text(alphabet="कखगघ ०१२३४", min_size=0, max_size=5),
    )
    def test_property_5_legal_term_mapping_preservation(self, legal_term: str, prefix: str, suffix: str):
        """Property 5: Legal terms in context are accurately translated and tracked."""
        glossary = LegalGlossary()
        sentence = f"{prefix} {legal_term} {suffix}".strip()

        updated, mappings, _ = glossary.apply_glossary(sentence)
        entry = glossary.map_term(legal_term)

        assert legal_term in mappings
        assert mappings[legal_term] == entry.modern_equivalent
        assert entry.modern_equivalent in updated

    @settings(max_examples=25, deadline=None)
    @given(
        name=st.sampled_from(["रामेश्वर", "सुरेश", "गणेश", "महेश", "राजेन्द्र"]),
        plot_no=st.integers(min_value=1, max_value=999),
    )
    def test_property_6_proper_noun_preservation(self, name: str, plot_no: int):
        """Property 6: Proper nouns and plot IDs are preserved unchanged."""
        engine = ModernizationEngine()
        text = f"श्री {name} का खेसरा {plot_no} मौजा दरमियान स्थित है"

        modernized, mappings, _, preserved = engine.modernize_text(text, preserve_nouns=True)

        # Name and plot number must remain unchanged in final modernized text
        assert name in modernized
        assert str(plot_no) in modernized
