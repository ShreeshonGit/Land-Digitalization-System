"""Unit tests for Kaithi alphabet dataset generation and character-level recognition."""

import pytest
import numpy as np

from kaithi_drishyam.recognition.alphabet_dataset import KAITHI_ALPHABET_MAP, KaithiAlphabetGenerator


def test_alphabet_map_coverage():
    assert len(KAITHI_ALPHABET_MAP) >= 50
    assert "𑂃" in KAITHI_ALPHABET_MAP
    assert KAITHI_ALPHABET_MAP["𑂃"]["devanagari"] == "अ"
    assert KAITHI_ALPHABET_MAP["𑂍"]["devanagari"] == "क"
    assert KAITHI_ALPHABET_MAP["𑂰"]["devanagari"] == "ा"



def test_generate_single_character():
    gen = KaithiAlphabetGenerator()
    img, char = gen.generate_single_character("𑂍", apply_aging=False)
    assert isinstance(img, np.ndarray)
    assert img.shape[0] == 64
    assert char == "𑂍"


def test_create_alphabet_dataset_splits():
    gen = KaithiAlphabetGenerator()
    dataset = gen.create_alphabet_dataset(samples_per_char=2)
    assert "train" in dataset
    assert "val" in dataset
    assert "test" in dataset
    assert len(dataset["train"]) > 0
