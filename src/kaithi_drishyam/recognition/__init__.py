"""Recognition module for Kaithi script OCR.

Provides:
- KaithiCRNN model architecture (ResNet CNN + Bi-LSTM + CTC)
- CTCDecoder with confidence scores & low-confidence flagging
- SyntheticDataGenerator with authentic Kaithi TTF fonts & aging effects
- CRNNTrainer and OCRDataset for training & validation
- Optional Tesseract-backed multilingual OCR for Latin/Devanagari documents
- RecognitionResult data model
"""

from kaithi_drishyam.recognition.models import BatchRecognitionResult, RecognitionResult
from kaithi_drishyam.recognition.charset import (
    NUM_CLASSES,
    BLANK_IDX,
    encode_text,
    decode_indices,
    VOCABULARY,
)
from kaithi_drishyam.recognition.multilingual import MultilingualOCR, MultilingualOCRError


def __getattr__(name: str):
    if name == "CTCDecoder":
        from kaithi_drishyam.recognition.decoder import CTCDecoder

        return CTCDecoder
    if name == "KaithiCRNN":
        from kaithi_drishyam.recognition.crnn import KaithiCRNN

        return KaithiCRNN
    if name == "SyntheticDataGenerator":
        from kaithi_drishyam.recognition.data_generator import SyntheticDataGenerator

        return SyntheticDataGenerator
    if name in {"CRNNTrainer", "OCRDataset", "collate_fn"}:
        from kaithi_drishyam.recognition import trainer

        return getattr(trainer, name)
    if name in {"KAITHI_ALPHABET_MAP", "KaithiAlphabetGenerator"}:
        from kaithi_drishyam.recognition import alphabet_dataset

        return getattr(alphabet_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "RecognitionResult",
    "BatchRecognitionResult",
    "KaithiCRNN",
    "MultilingualOCR",
    "MultilingualOCRError",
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
    "KAITHI_ALPHABET_MAP",
    "KaithiAlphabetGenerator",
]
