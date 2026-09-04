"""Direct Unicode character and ligature mapping from Kaithi script to Devanagari script."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


# Kaithi Unicode Block (U+11080 - U+110CF) to Devanagari Unicode Block (U+0900 - U+097F)
KAITHI_TO_DEVANAGARI_MAP: dict[str, str] = {
    # Independent Vowels
    "\U00011083": "अ",   # KAITHI LETTER A
    "\U00011084": "आ",   # KAITHI LETTER AA
    "\U00011085": "इ",   # KAITHI LETTER I
    "\U00011086": "ई",   # KAITHI LETTER II
    "\U00011087": "उ",   # KAITHI LETTER U
    "\U00011088": "ऊ",   # KAITHI LETTER UU
    "\U00011089": "ए",   # KAITHI LETTER E
    "\U0001108A": "ऐ",   # KAITHI LETTER AI
    "\U0001108B": "ओ",   # KAITHI LETTER O
    "\U0001108C": "औ",   # KAITHI LETTER AU

    # Consonants
    "\U0001108D": "क",   # KAITHI LETTER KA
    "\U0001108E": "ख",   # KAITHI LETTER KHA
    "\U0001108F": "ग",   # KAITHI LETTER GA
    "\U00011090": "घ",   # KAITHI LETTER GHA
    "\U00011091": "ङ",   # KAITHI LETTER NGA
    "\U00011092": "च",   # KAITHI LETTER CA
    "\U00011093": "छ",   # KAITHI LETTER CHA
    "\U00011094": "ज",   # KAITHI LETTER JA
    "\U00011095": "झ",   # KAITHI LETTER JHA
    "\U00011096": "ञ",   # KAITHI LETTER NYA
    "\U00011097": "ट",   # KAITHI LETTER TTA
    "\U00011098": "ठ",   # KAITHI LETTER TTHA
    "\U00011099": "ड",   # KAITHI LETTER DDA
    "\U0001109A": "ड़",   # KAITHI LETTER RRA (DDA with nukta)
    "\U0001109B": "ढ",   # KAITHI LETTER DDHA
    "\U0001109C": "ढ़",   # KAITHI LETTER RHA (DDHA with nukta)
    "\U0001109D": "ण",   # KAITHI LETTER NNA
    "\U0001109E": "त",   # KAITHI LETTER TA
    "\U0001109F": "थ",   # KAITHI LETTER THA
    "\U000110A0": "द",   # KAITHI LETTER DA
    "\U000110A1": "ध",   # KAITHI LETTER DHA
    "\U000110A2": "न",   # KAITHI LETTER NA
    "\U000110A3": "प",   # KAITHI LETTER PA
    "\U000110A4": "फ",   # KAITHI LETTER PHA
    "\U000110A5": "ब",   # KAITHI LETTER BA
    "\U000110A6": "भ",   # KAITHI LETTER BHA
    "\U000110A7": "म",   # KAITHI LETTER MA
    "\U000110A8": "य",   # KAITHI LETTER YA
    "\U000110A9": "र",   # KAITHI LETTER RA
    "\U000110AA": "ल",   # KAITHI LETTER LA
    "\U000110AB": "व",   # KAITHI LETTER VA
    "\U000110AC": "श",   # KAITHI LETTER SHA
    "\U000110AD": "ष",   # KAITHI LETTER SSA
    "\U000110AE": "स",   # KAITHI LETTER SA
    "\U000110AF": "ह",   # KAITHI LETTER HA

    # Vowel Signs (Matras)
    "\U000110B0": "ा",   # VOWEL SIGN AA
    "\U000110B1": "ि",   # VOWEL SIGN I
    "\U000110B2": "ी",   # VOWEL SIGN II
    "\U000110B3": "ु",   # VOWEL SIGN U
    "\U000110B4": "ू",   # VOWEL SIGN UU
    "\U000110B5": "े",   # VOWEL SIGN E
    "\U000110B6": "ै",   # VOWEL SIGN AI
    "\U000110B7": "ो",   # VOWEL SIGN O
    "\U000110B8": "ौ",   # VOWEL SIGN AU
    "\U000110B9": "्",   # VIRAMA (HALANT)
    "\U000110BA": "़",   # NUKTA
    "\U000110C2": "ृ",   # VOWEL SIGN VOCALIC R

    # Signs and Punctuation
    "\U00011080": "ँ",   # CANDRABINDU
    "\U00011081": "ं",   # ANUSVARA
    "\U00011082": "ः",   # VISARGA
    "\U000110BB": "॰",   # ABBREVIATION SIGN
    "\U000110BC": "•",   # ENUMERATION SIGN
    "\U000110BD": "-",   # OVERLINE / HYPHEN
    "\U000110BE": "§",   # SECTION MARK
    "\U000110BF": "¶",   # DOUBLE SECTION MARK
    "\U000110C0": "।",   # DANDA
    "\U000110C1": "॥",   # DOUBLE DANDA
}

# Reverse mapping for testing and synthetic text generation
DEVANAGARI_TO_KAITHI_MAP: dict[str, str] = {
    deva: kaithi for kaithi, deva in KAITHI_TO_DEVANAGARI_MAP.items()
}

# Archaic ligature and compound patterns commonly occurring in 19th/20th century documents
ARCHAIC_LIGATURE_MAP: dict[str, str] = {
    # Kaithi Ra conjuncts frequently written without full virama
    "\U000110A9\U000110B9": "र्",
    # Compound sibilants written interchangeably (Kaithi Sha/Sa variations)
    "\U000110AC\U000110BA": "श",
    # Archaic numerals or abbreviation symbols
    "\U000110BB\U0001108D": "क्र०",  # Abbreviation for "क्रमांक"
    "\U000110BB\U000110A7": "मौ०",  # Abbreviation for "मौजा"
    "\U000110BB\U0001108E": "खे०",  # Abbreviation for "खेसरा"
    "\U000110BB\U000110A4": "फा०",  # Abbreviation for "फासला"
    "\U000110BB\U000110A0": "द०",   # Abbreviation for "दखल"
}


class KaithiDevanagariMapper:
    """Handles character-level and ligature transliteration from Kaithi to Devanagari.

    Features:
    - 1-to-1 Unicode character mapping
    - Handling of archaic ligatures and abbreviations
    - Preservation of document structure, indentation, whitespace, and line breaks
    """

    def __init__(self):
        # Sort ligatures by length descending for greedy match
        self.ligatures = sorted(
            ARCHAIC_LIGATURE_MAP.items(), key=lambda x: len(x[0]), reverse=True
        )

    def kaithi_to_devanagari(self, kaithi_text: str) -> str:
        """Convert Kaithi text into standard Devanagari script.

        Args:
            kaithi_text: Input string (may contain Kaithi characters, numbers, and newlines).

        Returns:
            Equivalent Devanagari text preserving original structure.
        """
        if not kaithi_text:
            return ""

        # Handle archaic ligatures first
        text = kaithi_text
        for k_lig, d_lig in self.ligatures:
            text = text.replace(k_lig, d_lig)

        # Character by character transliteration
        output_chars: list[str] = []
        for ch in text:
            # Map Kaithi character if present; otherwise keep unchanged (whitespace, punctuation, etc.)
            output_chars.append(KAITHI_TO_DEVANAGARI_MAP.get(ch, ch))

        return "".join(output_chars)

    def devanagari_to_kaithi(self, devanagari_text: str) -> str:
        """Helper to convert standard Devanagari into Kaithi Unicode.

        Args:
            devanagari_text: Input Hindi text.

        Returns:
            Kaithi Unicode string.
        """
        output_chars: list[str] = []
        for ch in devanagari_text:
            output_chars.append(DEVANAGARI_TO_KAITHI_MAP.get(ch, ch))
        return "".join(output_chars)
