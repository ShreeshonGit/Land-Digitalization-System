"""Recognition module for Kaithi script OCR.

Provides:
- KaithiCRNN model architecture (ResNet CNN + Bi-LSTM + CTC)
- CTCDecoder with confidence scores & low-confidence flagging
- SyntheticDataGenerator with authentic Kaithi TTF fonts & aging effects
- CRNNTrainer and OCRDataset for training & validation
- RecognitionResult data model
"""

from kaithi_drishyam.recognition.models import RecognitionResult, BatchRecognitionResult
from kaithi_drishyam.recognition.charset import (
    NUM_CLASSES,
    BLANK_IDX,
    encode_text,
    decode_indices,
    VOCABULARY,
)
from kaithi_drishyam.recognition.decoder import CTCDecoder
from kaithi_drishyam.recognition.crnn import KaithiCRNN
from kaithi_drishyam.recognition.data_generator import SyntheticDataGenerator
from kaithi_drishyam.recognition.trainer import CRNNTrainer, OCRDataset, collate_fn

__all__ = [
    "RecognitionResult",
    "BatchRecognitionResult",
    "KaithiCRNN",
    "CTCDecoder",
    "SyntheticDataGenerator",
    "CRNNTrainer",
    "OCRDataset",
    "collate_fn",
    "NUM_CLASSES",
    "BLANK_IDX",
    "encode_text",
    "decode_indices",
    "VOCABULARY",
]
