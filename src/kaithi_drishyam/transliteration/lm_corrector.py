"""Contextual error correction using n-gram language modeling and character confusion analysis."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Optional
import math
import re
from loguru import logger

from kaithi_drishyam.config import settings


# Common OCR cursive confusion pairs in handwritten Kaithi/Devanagari
COMMON_CURSIVE_CONFUSIONS: dict[str, list[str]] = {
    # Visual glyph similarities in cursive handwriting
    "व": ["ब", "च"],
    "ब": ["व"],
    "घ": ["ध"],
    "ध": ["घ"],
    "म": ["भ"],
    "भ": ["म"],
    "ख": ["रव"],
    "ष": ["प"],
    "प": ["ष"],
    "ग": ["न"],
    "त": ["न"],
    "य": ["थ"],
    "थ": ["य"],
}

# Standard legal vocabulary for n-gram frequency lookup
COMMON_LEGAL_BIGRAMS = {
    ("मौजा", "संख्या"): 15.0,
    ("खेसरा", "संख्या"): 20.0,
    ("खाता", "संख्या"): 18.0,
    ("जमीन", "का"): 12.0,
    ("दखल", "कब्जा"): 14.0,
    ("दाखिल", "खारिज"): 22.0,
    ("उत्तर", "दक्षिण"): 16.0,
    ("पूरब", "पश्चिम"): 16.0,
    ("अधिकार", "अभिलेख"): 14.0,
    ("हक", "हिस्सा"): 12.0,
    ("मालगुजारी", "रसीद"): 10.0,
}


class LanguageModelCorrector:
    """Contextual probability corrector with KenLM support and robust offline fallback."""

    def __init__(self, model_path: Path | str | None = None):
        self.model_path = Path(model_path) if model_path else settings.get_model_path("pretrained/hindi_legal.arpa")
        self.kenlm_model = None
        self._load_model()

    def _load_model(self) -> None:
        """Attempt to load KenLM model if available and file exists."""
        if self.model_path.exists():
            try:
                import kenlm
                self.kenlm_model = kenlm.Model(str(self.model_path))
                logger.info(f"Loaded KenLM model from {self.model_path}")
            except Exception as e:
                logger.warning(f"Could not load KenLM model: {e}. Using statistical n-gram corrector.")
        else:
            logger.debug("KenLM model file not found. Using statistical n-gram fallback.")

    def score_sentence(self, sentence: str) -> float:
        """Calculate log probability of a sentence."""
        if self.kenlm_model is not None:
            return float(self.kenlm_model.score(sentence, bos=True, eos=True))

        # Fallback statistical scoring based on domain n-gram frequencies
        words = sentence.split()
        score = 0.0
        for i in range(len(words) - 1):
            pair = (words[i], words[i + 1])
            score += COMMON_LEGAL_BIGRAMS.get(pair, 1.0)
        return score

    def correct_ocr_errors(self, text: str) -> tuple[str, list[str]]:
        """Identify and correct cursive character confusions using contextual probability.

        Args:
            text: Transliterated Devanagari text.

        Returns:
            Tuple of (corrected_text, list_of_corrections_logged).
        """
        if not text.strip():
            return text, []

        corrections_logged: list[str] = []
        words = text.split()
        corrected_words: list[str] = list(words)

        for i, word in enumerate(words):
            # Check if this word can be candidate for substitution
            best_word = word
            best_score = self._eval_context_score(corrected_words, i, word)

            # Generate candidate substitutions based on cursive confusion patterns
            for original_char, alternatives in COMMON_CURSIVE_CONFUSIONS.items():
                if original_char in word:
                    for alt in alternatives:
                        candidate = word.replace(original_char, alt, 1)
                        cand_score = self._eval_context_score(corrected_words, i, candidate)
                        if cand_score > best_score + 1.5:  # Margin threshold
                            best_score = cand_score
                            best_word = candidate

            if best_word != word:
                corrections_logged.append(f"'{word}' -> '{best_word}'")
                corrected_words[i] = best_word

        corrected_text = " ".join(corrected_words)
        return corrected_text, corrections_logged

    def _eval_context_score(self, words: list[str], idx: int, candidate: str) -> float:
        """Evaluate local context window probability score for a candidate word."""
        temp_words = list(words)
        temp_words[idx] = candidate

        # Window of 2 words around target
        start = max(0, idx - 1)
        end = min(len(temp_words), idx + 2)
        window = " ".join(temp_words[start:end])
        return self.score_sentence(window)
