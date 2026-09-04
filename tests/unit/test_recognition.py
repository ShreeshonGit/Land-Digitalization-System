"""Unit tests for recognition module: CRNN architecture, decoder, data generator, and trainer."""

import pytest
import torch
import numpy as np
from pathlib import Path

from kaithi_drishyam.recognition import (
    KaithiCRNN,
    CTCDecoder,
    SyntheticDataGenerator,
    CRNNTrainer,
    OCRDataset,
    collate_fn,
    RecognitionResult,
    encode_text,
    decode_indices,
    NUM_CLASSES,
)
from torch.utils.data import DataLoader


class TestCharsetAndEncoding:
    """Test Kaithi character set and tokenizer."""

    def test_vocabulary_size(self):
        assert NUM_CLASSES > 50

    def test_encode_and_decode(self):
        text = "मौजा"
        encoded = encode_text(text)
        assert len(encoded) > 0
        decoded = decode_indices(encoded)
        assert decoded == text


class TestCTCDecoder:
    """Test greedy CTC decoder with confidence scoring."""

    def test_decode_simple_sequence(self):
        decoder = CTCDecoder(confidence_threshold=0.7)
        # Sequence with blank, token 1, token 1 (repeated), blank, token 2
        # Shape: (T=5, C=10)
        logits = np.zeros((5, 10))
        logits[0, 0] = 10.0  # blank
        logits[1, 1] = 10.0  # char 1
        logits[2, 1] = 10.0  # char 1 (should collapse)
        logits[3, 0] = 10.0  # blank
        logits[4, 2] = 10.0  # char 2

        result = decoder.decode_greedy(logits, image_width=100)
        assert isinstance(result, RecognitionResult)
        assert len(result.kaithi_text) == 2
        assert len(result.confidence_scores) == 2
        assert all(c > 0.9 for c in result.confidence_scores)

    def test_low_confidence_flagging(self):
        decoder = CTCDecoder(confidence_threshold=0.8)
        # Uniform logits -> low confidence
        logits = np.zeros((3, NUM_CLASSES))
        result = decoder.decode_greedy(logits, image_width=60)
        # Since highest prob is ~ 1/NUM_CLASSES < 0.8, if any non-blank decoded it should flag
        assert isinstance(result.low_confidence_regions, list)


class TestKaithiCRNN:
    """Test CRNN model forward pass and shapes."""

    def test_crnn_forward_shape(self):
        model = KaithiCRNN(hidden_size=64, num_layers=1)
        model.eval()

        # Batch of 2 images of shape (B=2, C=1, H=32, W=128)
        batch = torch.randn(2, 1, 32, 128)
        with torch.no_grad():
            log_probs = model(batch)

        # Output shape: (T, B, C) where T = W / 4 = 32
        assert log_probs.dim() == 3
        assert log_probs.shape[1] == 2
        assert log_probs.shape[2] == NUM_CLASSES
        assert log_probs.shape[0] == 32

    def test_recognize_method(self):
        model = KaithiCRNN(hidden_size=64, num_layers=1)
        batch = torch.randn(2, 1, 32, 128)
        results = model.recognize(batch, image_widths=[128, 128])
        assert len(results) == 2
        assert isinstance(results[0], RecognitionResult)


class TestSyntheticDataGenerator:
    """Test synthetic sample generation and aging effects."""

    def test_render_and_aging(self):
        generator = SyntheticDataGenerator()
        text = "मौजा १२३"
        clean_img = generator.render_kaithi_text(text)
        assert isinstance(clean_img, np.ndarray)
        assert clean_img.shape[0] == 32  # Height must be 32

        aged_img = generator.apply_aging_effects(clean_img)
        assert aged_img.shape == clean_img.shape

    def test_create_dataset_splits(self):
        generator = SyntheticDataGenerator()
        splits = generator.create_dataset(size=10, train_ratio=0.7, val_ratio=0.2)
        assert len(splits["train"]) == 7
        assert len(splits["val"]) == 2
        assert len(splits["test"]) == 1


class TestTrainer:
    """Test dataset loader, batch collation, and training step."""

    def test_training_epoch(self):
        generator = SyntheticDataGenerator()
        samples = [generator.generate_random_kaithi_sample() for _ in range(4)]
        dataset = OCRDataset(samples)
        dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)

        model = KaithiCRNN(hidden_size=32, num_layers=1)
        trainer = CRNNTrainer(model=model, learning_rate=1e-3, device="cpu")

        loss = trainer.train_epoch(dataloader)
        assert not np.isnan(loss)

        metrics = trainer.evaluate(dataloader)
        assert "cer" in metrics
        assert "wer" in metrics
        assert "val_loss" in metrics
