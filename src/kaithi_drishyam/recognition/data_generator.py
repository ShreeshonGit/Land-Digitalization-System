"""Synthetic data generation pipeline with authentic Kaithi fonts and document aging effects."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple, Optional
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import albumentations as A

from kaithi_drishyam.config import settings
from kaithi_drishyam.recognition.charset import (
    KAITHI_VOWELS,
    KAITHI_CONSONANTS,
    KAITHI_VOWEL_SIGNS,
    KAITHI_SIGNS,
)


class SyntheticDataGenerator:
    """Generates synthetic handwritten Kaithi training data.

    Features:
    1. Renders text using authentic Kaithi TTF fonts.
    2. Applies realistic document aging effects:
       - Ink-bleed, feathering, smudges
       - Fading, paper discoloration, stains
       - Historical document folds, wrinkles, and grain
    3. Manages dataset splits (train, val, test).
    """

    DEFAULT_TERMS = [
        # Common historical land and revenue records vocabulary (Hindi)
        "मौजा", "खेसरा", "जमीन", "खाता", "रैयत", "जमाबंदी", "तौजी", "रकबा",
        "दखल", "चौहद्दी", "उत्तर", "दक्षिण", "पूरब", "पश्चिम", "काश्तकार",
        "लगान", "मालगुजारी", "परगना", "थाना", "जिला", "बटाईदार", "किस्तवार",
        "हकदार", "सदर", "खतियान", "दाखिल", "खारिज", "वारिसान", "इकरारनामा",
        # Multilingual English Land Record terms
        "Plot No", "Survey No", "Revenue Record", "District", "Village",
        "Land Area", "Khasra", "Khata No", "Deed of Sale", "State Government",
        "Bihar", "Uttar Pradesh", "Collectorate", "Stamp Duty", "Registration",
    ]

    def __init__(
        self,
        font_dir: Path | str | None = None,
        output_dir: Path | str | None = None,
        image_height: int = 32,
    ):
        """Initialize generator.

        Args:
            font_dir: Directory containing TTF fonts.
            output_dir: Directory to save generated synthetic datasets.
            image_height: Target line image height (typically 32).
        """
        self.font_dir = Path(font_dir) if font_dir else settings.get_data_path("fonts")
        self.output_dir = Path(output_dir) if output_dir else settings.get_data_path("synthetic")
        self.image_height = image_height

        # Discover available fonts
        self.font_paths = list(self.font_dir.glob("*.ttf")) + list(self.font_dir.glob("*.otf"))

        # Setup Albumentations augmentation pipeline for historical aging artifacts
        self.aging_transform = A.Compose([
            # Paper color and texture variation
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
            A.GaussNoise(p=0.5),
            # Ink bleed and degradation
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=0.5),
                A.GaussianBlur(blur_limit=3, p=0.5),
            ], p=0.5),
            # Historical stains and folds
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(2, 6),
                hole_width_range=(5, 25),
                fill=200,
                p=0.4,
            ),
        ])

    def render_kaithi_text(
        self,
        text: str,
        font_size: int = 26,
        font_path: Path | None = None,
    ) -> np.ndarray:
        """Render a Kaithi or Hindi string onto an image canvas using Pillow.

        Args:
            text: Text string to render.
            font_size: Font size in points.
            font_path: Specific font file to use.

        Returns:
            Grayscale numpy array with black text on white background.
        """
        chosen_font = font_path or (self.font_paths[0] if self.font_paths else None)

        try:
            if chosen_font and os.path.exists(chosen_font):
                font = ImageFont.truetype(str(chosen_font), font_size)
            else:
                font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        # Measure text dimensions
        dummy_img = Image.new("L", (1, 1), color=255)
        draw = ImageDraw.Draw(dummy_img)
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = max(10, bbox[2] - bbox[0] + 16)
        text_h = max(10, bbox[3] - bbox[1] + 8)

        # Create canvas and draw text
        img = Image.new("L", (text_w, text_h), color=255)
        draw = ImageDraw.Draw(img)
        draw.text((8, 4), text, font=font, fill=0)

        # Resize to standard OCR height while preserving aspect ratio
        img_np = np.array(img, dtype=np.uint8)
        h, w = img_np.shape[:2]
        new_w = max(32, int(w * (self.image_height / float(h))))
        resized = cv2.resize(img_np, (new_w, self.image_height), interpolation=cv2.INTER_AREA)

        return resized

    def apply_aging_effects(self, image: np.ndarray) -> np.ndarray:
        """Apply ink-bleed, paper discoloration, and stains using Albumentations.

        Args:
            image: Clean grayscale input image.

        Returns:
            Aged grayscale image.
        """
        # Convert to RGB for Albumentations filters
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        augmented = self.aging_transform(image=rgb)["image"]
        aged_gray = cv2.cvtColor(augmented, cv2.COLOR_RGB2GRAY)
        return aged_gray

    def generate_random_kaithi_sample(self) -> tuple[str, np.ndarray]:
        """Generate a random Kaithi text sample and its aged synthetic image.

        Returns:
            Tuple of (ground_truth_text, aged_image_array).
        """
        # Pick random legal terms or compose synthetic words
        if random.random() < 0.6:
            text = random.choice(self.DEFAULT_TERMS)
            if random.random() < 0.4:
                text += f" {random.randint(1, 999)}"
        else:
            # Generate random combination of Kaithi characters
            chars = []
            for _ in range(random.randint(3, 8)):
                c = random.choice(KAITHI_CONSONANTS)
                chars.append(c)
                if random.random() < 0.5:
                    chars.append(random.choice(KAITHI_VOWEL_SIGNS))
            text = "".join(chars)

        clean_img = self.render_kaithi_text(text)
        aged_img = self.apply_aging_effects(clean_img)
        return text, aged_img

    def create_dataset(
        self,
        size: int = 100,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> dict[str, list[tuple[str, np.ndarray]]]:
        """Generate a split dataset (train, val, test).

        Args:
            size: Total number of samples.
            train_ratio: Proportion for training.
            val_ratio: Proportion for validation.

        Returns:
            Dictionary with 'train', 'val', and 'test' sample lists.
        """
        samples = [self.generate_random_kaithi_sample() for _ in range(size)]
        n_train = int(size * train_ratio)
        n_val = int(size * val_ratio)

        splits = {
            "train": samples[:n_train],
            "val": samples[n_train : n_train + n_val],
            "test": samples[n_train + n_val :],
        }
        return splits
