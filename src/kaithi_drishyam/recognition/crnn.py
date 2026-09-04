"""CRNN Architecture (CNN Feature Extractor + Bi-LSTM + CTC) for Kaithi OCR."""

from __future__ import annotations

import torch
import torch.nn as nn

from kaithi_drishyam.config import settings
from kaithi_drishyam.recognition.charset import NUM_CLASSES
from kaithi_drishyam.recognition.decoder import CTCDecoder
from kaithi_drishyam.recognition.models import RecognitionResult


class OCRBackbone(nn.Module):
    """VGG/ResNet-style CNN feature extractor customized for text line OCR.

    Designed for input (B, 1, 32, W).
    Downsamples height from 32 to 1 (stride 32 in height),
    and width by a factor of 4 (stride 4 in width) to provide fine temporal resolution
    for cursive sequence decoding.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32 -> 16 height, W -> W/2
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 64, 16, W/2)

            # Block 2: 16 -> 8 height, W/2 -> W/4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 128, 8, W/4)

            # Block 3: 8 -> 4 height, retain width (stride=(2, 1))
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 256, 4, W/4)

            # Block 4: 4 -> 2 height, retain width
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 512, 2, W/4)

            # Block 5: 2 -> 1 height, retain width
            nn.Conv2d(512, 512, kernel_size=(2, 1), stride=(2, 1), padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),  # (B, 512, 1, W/4)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, 1, 32, W).

        Returns:
            Features of shape (B, 512, 1, W/4).
        """
        return self.features(x)


class KaithiCRNN(nn.Module):
    """Convolutional Recurrent Neural Network (CRNN) for cursive Kaithi script OCR.

    Architecture:
    1. CNN Backbone: Customized feature extractor (downsamples W by 4, H to 1)
    2. Recurrent Processor: 2-layer Bidirectional LSTM
    3. Fully Connected Projection: Maps to Kaithi vocabulary logits (NUM_CLASSES)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        hidden_size: int = settings.crnn_hidden_size,
        num_layers: int = settings.crnn_num_layers,
        dropout: float = settings.crnn_dropout,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 1. CNN Feature Extractor
        self.cnn = OCRBackbone()
        self.cnn_out_dim = 512

        # 2. Sequence Processor (Bidirectional LSTM)
        self.rnn = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=False,  # (T, B, input_size)
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # 3. Output Projection (hidden_size * 2 for bidirectional)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.decoder = CTCDecoder(confidence_threshold=settings.confidence_threshold)

    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        """Forward pass through CRNN.

        Args:
            image_batch: (B, 1, H, W) normalized image tensor with H=32.

        Returns:
            Log-probabilities of shape (T, B, num_classes) suitable for nn.CTCLoss.
        """
        # Feature extraction: (B, 512, 1, W_seq) where W_seq = W // 4
        features = self.cnn(image_batch)

        # Squeeze height dimension: (B, 512, W_seq)
        features = features.squeeze(2)

        # Transpose to (W_seq, B, 512) for PyTorch RNN sequence processing
        # W_seq is the time dimension T
        features = features.permute(2, 0, 1)

        # RNN sequence processing: (T, B, hidden_size * 2)
        rnn_out, _ = self.rnn(features)

        # Fully connected projection: (T, B, num_classes)
        logits = self.fc(rnn_out)

        # Log softmax for CTC Loss
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs

    def recognize(
        self,
        image_batch: torch.Tensor,
        image_widths: list[int] | None = None,
    ) -> list[RecognitionResult]:
        """Inference helper: predicts and decodes text lines with confidence scores.

        Args:
            image_batch: (B, 1, H, W) tensor.
            image_widths: Optional list of actual image widths.

        Returns:
            List of RecognitionResult objects.
        """
        self.eval()
        with torch.no_grad():
            log_probs = self.forward(image_batch)
            # Transpose to (B, T, C) for decoding
            log_probs_b = log_probs.permute(1, 0, 2)
            results = self.decoder.decode_batch(log_probs_b, image_widths=image_widths)
        return results
