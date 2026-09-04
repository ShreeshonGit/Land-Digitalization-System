"""Property-based tests for Phase 2: CRNN Recognition and Synthetic Data Generation.

Validates:
- Property 4: CRNN Recognition Output Validation (Requirements 3.1, 3.2, 3.3, 3.4, 3.5)
- Property 7: Synthetic Data Generation Pipeline (Requirements 6.1, 6.2, 6.3, 6.4, 6.5)
"""

import pytest
import torch
import numpy as np
from hypothesis import given, strategies as st, settings, HealthCheck

from kaithi_drishyam.recognition import (
    KaithiCRNN,
    CTCDecoder,
    SyntheticDataGenerator,
    RecognitionResult,
    NUM_CLASSES,
)


class TestRecognitionProperties:
    """Property-based tests for CRNN and synthetic generation."""

    @settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        batch_size=st.integers(min_value=1, max_value=3),
        width_multiplier=st.integers(min_value=8, max_value=24),
    )
    def test_crnn_output_shape_and_range_property(self, batch_size: int, width_multiplier: int):
        """Property 4: For any valid line image batch, CRNN outputs valid log_probs."""
        model = KaithiCRNN(hidden_size=32, num_layers=1)
        model.eval()

        width = width_multiplier * 4
        img_batch = torch.rand((batch_size, 1, 32, width), dtype=torch.float32)

        with torch.no_grad():
            log_probs = model(img_batch)  # (T, B, C)

        expected_t = width // 4
        assert log_probs.shape == (expected_t, batch_size, NUM_CLASSES)
        assert not torch.isnan(log_probs).any()
        assert not torch.isinf(log_probs).any()

    @settings(max_examples=25, deadline=None)
    @given(
        timesteps=st.integers(min_value=5, max_value=30),
        confidence_threshold=st.floats(min_value=0.4, max_value=0.9),
    )
    def test_ctc_decoder_confidence_and_positions_property(
        self, timesteps: int, confidence_threshold: float
    ):
        """Property 4: Decoder produces valid confidence scores and bounded regions."""
        decoder = CTCDecoder(confidence_threshold=confidence_threshold)
        logits = np.random.randn(timesteps, NUM_CLASSES)

        result = decoder.decode_greedy(logits, image_width=timesteps * 4)

        assert isinstance(result, RecognitionResult)
        assert len(result.confidence_scores) == len(result.kaithi_text)
        assert len(result.character_positions) == len(result.kaithi_text)

        # All confidences must be valid probabilities between 0 and 1
        for score in result.confidence_scores:
            assert 0.0 <= score <= 1.0

        # All character positions must be within image bounds
        for x_start, x_end in result.character_positions:
            assert 0 <= x_start <= x_end <= timesteps * 4

    @settings(max_examples=15, deadline=None)
    @given(
        text_length=st.integers(min_value=1, max_value=6),
    )
    def test_synthetic_data_generation_property(self, text_length: int):
        """Property 7: Synthetic generator renders non-empty aged images of height 32."""
        generator = SyntheticDataGenerator()
        sample_chars = ["म", "ौ", "ज", "ा", "१", "२"]
        text = "".join(sample_chars[:text_length])

        img = generator.render_kaithi_text(text)
        assert img.shape[0] == 32
        assert img.shape[1] >= 32

        aged = generator.apply_aging_effects(img)
        assert aged.shape == img.shape
        assert aged.dtype == np.uint8
