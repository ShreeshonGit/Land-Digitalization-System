"""Kaithi script character set and vocabulary mapping for CTC decoding."""

from __future__ import annotations

# CTC blank token is conventionally mapped to index 0.
CTC_BLANK = "<blank>"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

# Authentic Kaithi Characters (Unicode block U+11080 - U+110CF)
KAITHI_VOWELS = [
    "\U00011083",  # KAITHI LETTER A
    "\U00011084",  # KAITHI LETTER AA
    "\U00011085",  # KAITHI LETTER I
    "\U00011086",  # KAITHI LETTER II
    "\U00011087",  # KAITHI LETTER U
    "\U00011088",  # KAITHI LETTER UU
    "\U00011089",  # KAITHI LETTER E
    "\U0001108A",  # KAITHI LETTER AI
    "\U0001108B",  # KAITHI LETTER O
    "\U0001108C",  # KAITHI LETTER AU
]

KAITHI_CONSONANTS = [
    "\U0001108D",  # KAITHI LETTER KA
    "\U0001108E",  # KAITHI LETTER KHA
    "\U0001108F",  # KAITHI LETTER GA
    "\U00011090",  # KAITHI LETTER GHA
    "\U00011091",  # KAITHI LETTER NGA
    "\U00011092",  # KAITHI LETTER CA
    "\U00011093",  # KAITHI LETTER CHA
    "\U00011094",  # KAITHI LETTER JA
    "\U00011095",  # KAITHI LETTER JHA
    "\U00011096",  # KAITHI LETTER NYA
    "\U00011097",  # KAITHI LETTER TTA
    "\U00011098",  # KAITHI LETTER TTHA
    "\U00011099",  # KAITHI LETTER DDA
    "\U0001109A",  # KAITHI LETTER RRA (DDA with nukta)
    "\U0001109B",  # KAITHI LETTER DDHA
    "\U0001109C",  # KAITHI LETTER RHA (DDHA with nukta)
    "\U0001109D",  # KAITHI LETTER NNA
    "\U0001109E",  # KAITHI LETTER TA
    "\U0001109F",  # KAITHI LETTER THA
    "\U000110A0",  # KAITHI LETTER DA
    "\U000110A1",  # KAITHI LETTER DHA
    "\U000110A2",  # KAITHI LETTER NA
    "\U000110A3",  # KAITHI LETTER PA
    "\U000110A4",  # KAITHI LETTER PHA
    "\U000110A5",  # KAITHI LETTER BA
    "\U000110A6",  # KAITHI LETTER BHA
    "\U000110A7",  # KAITHI LETTER MA
    "\U000110A8",  # KAITHI LETTER YA
    "\U000110A9",  # KAITHI LETTER RA
    "\U000110AA",  # KAITHI LETTER LA
    "\U000110AB",  # KAITHI LETTER VA
    "\U000110AC",  # KAITHI LETTER SHA
    "\U000110AD",  # KAITHI LETTER SSA
    "\U000110AE",  # KAITHI LETTER SA
    "\U000110AF",  # KAITHI LETTER HA
]

KAITHI_VOWEL_SIGNS = [
    "\U000110B0",  # VOWEL SIGN AA
    "\U000110B1",  # VOWEL SIGN I
    "\U000110B2",  # VOWEL SIGN II
    "\U000110B3",  # VOWEL SIGN U
    "\U000110B4",  # VOWEL SIGN UU
    "\U000110B5",  # VOWEL SIGN E
    "\U000110B6",  # VOWEL SIGN AI
    "\U000110B7",  # VOWEL SIGN O
    "\U000110B8",  # VOWEL SIGN AU
    "\U000110B9",  # VIRAMA (HALANT)
    "\U000110BA",  # NUKTA
]

KAITHI_SIGNS = [
    "\U00011080",  # CANDRABINDU
    "\U00011081",  # ANUSVARA
    "\U00011082",  # VISARGA
    "\U000110BB",  # ABBREVIATION SIGN
    "\U000110BC",  # ENUMERATION SIGN
    "\U000110BD",  # OVERLINE
    "\U000110BE",  # SECTION MARK
    "\U000110BF",  # DOUBLE SECTION MARK
    "\U000110C0",  # DANDA
    "\U000110C1",  # DOUBLE DANDA
]

# Devanagari characters for bilingual synthetic generation and ground-truth text
DEVANAGARI_CHARS = [
    "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ",
    "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ",
    "ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न",
    "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श", "ष", "स", "ह",
    "ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "्", "ं", "ः", "ँ", "़",
]

# English alphabet (lower and upper case) for multilingual OCR
ENGLISH_CHARS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

COMMON_PUNCTUATION = [
    " ",
    ",",
    ".",
    "-",
    "/",
    "(",
    ")",
    ":",
    ";",
    "०", "१", "२", "३", "४", "५", "६", "७", "८", "९",  # Indic numerals
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",  # ASCII numerals
]

# Complete vocabulary list: index 0 is CTC_BLANK
VOCABULARY: list[str] = (
    [CTC_BLANK]
    + KAITHI_VOWELS
    + KAITHI_CONSONANTS
    + KAITHI_VOWEL_SIGNS
    + KAITHI_SIGNS
    + DEVANAGARI_CHARS
    + ENGLISH_CHARS
    + COMMON_PUNCTUATION
)

CHAR_TO_IDX: dict[str, int] = {char: idx for idx, char in enumerate(VOCABULARY)}
IDX_TO_CHAR: dict[int, str] = {idx: char for idx, char in enumerate(VOCABULARY)}
NUM_CLASSES: int = len(VOCABULARY)
BLANK_IDX: int = 0


def encode_text(text: str) -> list[int]:
    """Encode a Kaithi/Devanagari string into a list of class indices."""
    indices = []
    for ch in text:
        if ch in CHAR_TO_IDX:
            indices.append(CHAR_TO_IDX[ch])
        else:
            continue
    return indices


def decode_indices(indices: list[int]) -> str:
    """Decode a list of raw class indices back into text without CTC collapsing."""
    chars = []
    for idx in indices:
        if idx != BLANK_IDX and idx in IDX_TO_CHAR:
            chars.append(IDX_TO_CHAR[idx])
    return "".join(chars)
