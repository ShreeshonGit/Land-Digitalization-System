"""Kaithi alphabet dataset generator and character-level training utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kaithi_drishyam.config import settings
from kaithi_drishyam.recognition.charset import CHAR_TO_IDX, VOCABULARY
from kaithi_drishyam.recognition.data_generator import SyntheticDataGenerator

# Complete Kaithi Alphabet Inventory (Vowels, Consonants, Signs, Matras)
KAITHI_ALPHABET_MAP = {
    # Vowels (स्वर)
    "\U00011083": {"devanagari": "अ", "name": "Kaithi Letter A", "type": "vowel"},
    "\U00011084": {"devanagari": "आ", "name": "Kaithi Letter AA", "type": "vowel"},
    "\U00011085": {"devanagari": "इ", "name": "Kaithi Letter I", "type": "vowel"},
    "\U00011086": {"devanagari": "ई", "name": "Kaithi Letter II", "type": "vowel"},
    "\U00011087": {"devanagari": "उ", "name": "Kaithi Letter U", "type": "vowel"},
    "\U00011088": {"devanagari": "ऊ", "name": "Kaithi Letter UU", "type": "vowel"},
    "\U00011089": {"devanagari": "ए", "name": "Kaithi Letter E", "type": "vowel"},
    "\U0001108A": {"devanagari": "ऐ", "name": "Kaithi Letter AI", "type": "vowel"},
    "\U0001108B": {"devanagari": "ओ", "name": "Kaithi Letter O", "type": "vowel"},
    "\U0001108C": {"devanagari": "औ", "name": "Kaithi Letter AU", "type": "vowel"},

    # Consonants (व्यंजन)
    "\U0001108D": {"devanagari": "क", "name": "Kaithi Letter KA", "type": "consonant"},
    "\U0001108E": {"devanagari": "ख", "name": "Kaithi Letter KHA", "type": "consonant"},
    "\U0001108F": {"devanagari": "ग", "name": "Kaithi Letter GA", "type": "consonant"},
    "\U00011090": {"devanagari": "घ", "name": "Kaithi Letter GHA", "type": "consonant"},
    "\U00011091": {"devanagari": "ङ", "name": "Kaithi Letter NGA", "type": "consonant"},
    "\U00011092": {"devanagari": "च", "name": "Kaithi Letter CA", "type": "consonant"},
    "\U00011093": {"devanagari": "छ", "name": "Kaithi Letter CHA", "type": "consonant"},
    "\U00011094": {"devanagari": "ज", "name": "Kaithi Letter JA", "type": "consonant"},
    "\U00011095": {"devanagari": "झ", "name": "Kaithi Letter JHA", "type": "consonant"},
    "\U00011096": {"devanagari": "ञ", "name": "Kaithi Letter NYA", "type": "consonant"},
    "\U00011097": {"devanagari": "ट", "name": "Kaithi Letter TTA", "type": "consonant"},
    "\U00011098": {"devanagari": "ठ", "name": "Kaithi Letter TTHA", "type": "consonant"},
    "\U00011099": {"devanagari": "ड", "name": "Kaithi Letter DDA", "type": "consonant"},
    "\U0001109A": {"devanagari": "ड़", "name": "Kaithi Letter RRA (DDA with nukta)", "type": "consonant"},
    "\U0001109B": {"devanagari": "ढ", "name": "Kaithi Letter DDHA", "type": "consonant"},
    "\U0001109C": {"devanagari": "ढ़", "name": "Kaithi Letter RHA (DDHA with nukta)", "type": "consonant"},
    "\U0001109D": {"devanagari": "ण", "name": "Kaithi Letter NNA", "type": "consonant"},
    "\U0001109E": {"devanagari": "त", "name": "Kaithi Letter TA", "type": "consonant"},
    "\U0001109F": {"devanagari": "थ", "name": "Kaithi Letter THA", "type": "consonant"},
    "\U000110A0": {"devanagari": "द", "name": "Kaithi Letter DA", "type": "consonant"},
    "\U000110A1": {"devanagari": "ध", "name": "Kaithi Letter DHA", "type": "consonant"},
    "\U000110A2": {"devanagari": "न", "name": "Kaithi Letter NA", "type": "consonant"},
    "\U000110A3": {"devanagari": "प", "name": "Kaithi Letter PA", "type": "consonant"},
    "\U000110A4": {"devanagari": "फ", "name": "Kaithi Letter PHA", "type": "consonant"},
    "\U000110A5": {"devanagari": "ब", "name": "Kaithi Letter BA", "type": "consonant"},
    "\U000110A6": {"devanagari": "भ", "name": "Kaithi Letter BHA", "type": "consonant"},
    "\U000110A7": {"devanagari": "म", "name": "Kaithi Letter MA", "type": "consonant"},
    "\U000110A8": {"devanagari": "य", "name": "Kaithi Letter YA", "type": "consonant"},
    "\U000110A9": {"devanagari": "र", "name": "Kaithi Letter RA", "type": "consonant"},
    "\U000110AA": {"devanagari": "ल", "name": "Kaithi Letter LA", "type": "consonant"},
    "\U000110AB": {"devanagari": "व", "name": "Kaithi Letter VA", "type": "consonant"},
    "\U000110AC": {"devanagari": "श", "name": "Kaithi Letter SHA", "type": "consonant"},
    "\U000110AD": {"devanagari": "ष", "name": "Kaithi Letter SSA", "type": "consonant"},
    "\U000110AE": {"devanagari": "स", "name": "Kaithi Letter SA", "type": "consonant"},
    "\U000110AF": {"devanagari": "ह", "name": "Kaithi Letter HA", "type": "consonant"},

    # Vowel Signs / Matras (मात्राएं)
    "\U000110B0": {"devanagari": "ा", "name": "Kaithi Vowel Sign AA", "type": "matra"},
    "\U000110B1": {"devanagari": "ि", "name": "Kaithi Vowel Sign I", "type": "matra"},
    "\U000110B2": {"devanagari": "ी", "name": "Kaithi Vowel Sign II", "type": "matra"},
    "\U000110B3": {"devanagari": "ु", "name": "Kaithi Vowel Sign U", "type": "matra"},
    "\U000110B4": {"devanagari": "ू", "name": "Kaithi Vowel Sign UU", "type": "matra"},
    "\U000110B5": {"devanagari": "े", "name": "Kaithi Vowel Sign E", "type": "matra"},
    "\U000110B6": {"devanagari": "ै", "name": "Kaithi Vowel Sign AI", "type": "matra"},
    "\U000110B7": {"devanagari": "ो", "name": "Kaithi Vowel Sign O", "type": "matra"},
    "\U000110B8": {"devanagari": "ौ", "name": "Kaithi Vowel Sign AU", "type": "matra"},
    "\U000110B9": {"devanagari": "्", "name": "Kaithi Sign Virama (Halant)", "type": "sign"},
    "\U000110BA": {"devanagari": "़", "name": "Kaithi Sign Nukta", "type": "sign"},
    "\U000110C2": {"devanagari": "ृ", "name": "Kaithi Vowel Sign Vocalic R", "type": "matra"},
}


class KaithiAlphabetGenerator:
    """Generates synthetic character-level training pairs and character sequences."""

    def __init__(self, font_path: Optional[Path] = None, image_height: int = 64) -> None:
        self.font_path = font_path or settings.get_data_path("fonts/NotoSansKaithi-Regular.ttf")
        self.image_height = image_height
        self.base_generator = SyntheticDataGenerator(font_dir=self.font_path.parent if self.font_path.exists() else None)

    def generate_single_character(
        self,
        char: str,
        font_size: int = 40,
        apply_aging: bool = True,
    ) -> Tuple[np.ndarray, str]:
        """Render a single Kaithi character glyph with background aging effects."""
        img_w = 64
        img_h = self.image_height

        # Create PIL canvas with parchment-like background
        bg_color = (random.randint(235, 255), random.randint(225, 245), random.randint(200, 230))
        img = Image.new("RGB", (img_w, img_h), color=bg_color)
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype(str(self.font_path), size=font_size)
        except Exception:
            font = ImageFont.load_default()

        # Center character
        ink_color = (random.randint(20, 50), random.randint(15, 40), random.randint(15, 35))
        draw.text((img_w // 4, img_h // 6), char, font=font, fill=ink_color)

        np_img = np.array(img.convert("L"))
        if apply_aging:
            np_img = self.base_generator.apply_aging_effects(np_img)
        return np_img, char

    def create_alphabet_dataset(
        self, samples_per_char: int = 20
    ) -> Dict[str, List[Tuple[str, np.ndarray]]]:
        """Generate a complete labeled dataset for all Kaithi alphabets."""
        samples: List[Tuple[str, np.ndarray]] = []
        for char in KAITHI_ALPHABET_MAP.keys():
            for _ in range(samples_per_char):
                img, label = self.generate_single_character(char, apply_aging=True)
                samples.append((label, img))

        random.shuffle(samples)
        n = len(samples)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)

        return {
            "train": samples[:train_end],
            "val": samples[train_end:val_end],
            "test": samples[val_end:],
        }
