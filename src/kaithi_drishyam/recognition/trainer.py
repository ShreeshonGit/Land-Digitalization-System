"""Model training, validation, and checkpointing for Kaithi CRNN model."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from loguru import logger

from kaithi_drishyam.config import settings
from kaithi_drishyam.recognition.charset import encode_text, BLANK_IDX
from kaithi_drishyam.recognition.crnn import KaithiCRNN
from kaithi_drishyam.utils.metrics import calculate_cer, calculate_wer


class OCRDataset(Dataset):
    """PyTorch dataset for text line images and Kaithi text labels."""

    def __init__(self, samples: list[tuple[str, Any]], max_width: int = 512):
        self.samples = samples
        self.max_width = max_width

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int, str]:
        item1, item2 = self.samples[idx]
        if isinstance(item1, str):
            text, img_np = item1, item2
        else:
            img_np, text = item1, item2

        import cv2

        # Ensure 2D grayscale
        if len(img_np.shape) == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if img_np.shape[2] == 3 else img_np[:, :, 0]

        # Resize to fixed height 32
        h, w = img_np.shape[:2]
        if h != 32:
            new_w = max(16, int(w * (32.0 / max(1, h))))
            img_np = cv2.resize(img_np, (new_w, 32), interpolation=cv2.INTER_AREA)
            h, w = 32, new_w

        if w > self.max_width:
            img_np = cv2.resize(img_np, (self.max_width, 32), interpolation=cv2.INTER_AREA)
            w = self.max_width

        img_tensor = torch.from_numpy(img_np).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)  # (1, 32, W)

        encoded = encode_text(text)
        target_tensor = torch.tensor(encoded, dtype=torch.long)
        return img_tensor, target_tensor, w, len(encoded), text


def collate_fn(batch):
    """Pads images along width and concatenates target sequences for CTCLoss."""
    images, targets, widths, target_lengths, raw_texts = zip(*batch)

    # Pad images to max width in current batch
    max_w = max(widths)
    max_w = max(32, (max_w + 3) // 4 * 4)  # Align to multiple of 4

    batch_size = len(images)
    padded_images = torch.ones((batch_size, 1, 32, max_w), dtype=torch.float32)

    # Sequence length output from CNN after downsampling width by 4
    total_timesteps = max_w // 4

    for i, (img, w) in enumerate(zip(images, widths)):
        padded_images[i, :, :, :w] = img[:, :, :w]

    # Input lengths for CTCLoss must be <= total_timesteps output by CRNN
    # and >= target_length to be decodable by CTC
    input_lengths = []
    for w, tgt_len in zip(widths, target_lengths):
        seq_len = min(total_timesteps, max(1, w // 4))
        # Clamp to ensure CTC validity: input_length >= target_length
        seq_len = min(total_timesteps, max(seq_len, tgt_len))
        input_lengths.append(seq_len)

    input_lengths_tensor = torch.tensor(input_lengths, dtype=torch.long)

    # Flatten targets for CTCLoss
    flattened_targets = torch.cat(targets)
    target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)

    return padded_images, flattened_targets, input_lengths_tensor, target_lengths_tensor, raw_texts


class CRNNTrainer:
    """Trainer and evaluator for KaithiCRNN."""

    def __init__(
        self,
        model: KaithiCRNN | None = None,
        learning_rate: float = 1e-3,
        device: str | None = None,
    ):
        self.device = device or settings.device
        self.model = model if model is not None else KaithiCRNN()
        self.model.to(self.device)

        self.criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0

        for batch_idx, (imgs, targets, in_lens, tgt_lens, _) in enumerate(dataloader):
            imgs = imgs.to(self.device)
            targets = targets.to(self.device)
            in_lens = in_lens.to(self.device)
            tgt_lens = tgt_lens.to(self.device)

            self.optimizer.zero_grad()
            log_probs = self.model(imgs)  # (T, B, C)
            loss = self.criterion(log_probs, targets, in_lens, tgt_lens)

            if not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optimizer.step()
                total_loss += loss.item()

        return total_loss / max(1, len(dataloader))

    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        """Evaluate model CER and WER metrics following Bhashini benchmarks."""
        self.model.eval()
        all_cer: list[float] = []
        all_wer: list[float] = []
        total_loss = 0.0

        with torch.no_grad():
            for imgs, targets, in_lens, tgt_lens, raw_texts in dataloader:
                imgs = imgs.to(self.device)
                targets = targets.to(self.device)
                in_lens = in_lens.to(self.device)
                tgt_lens = tgt_lens.to(self.device)

                log_probs = self.model(imgs)
                loss = self.criterion(log_probs, targets, in_lens, tgt_lens)
                if not torch.isnan(loss):
                    total_loss += loss.item()

                # Decode batch
                log_probs_b = log_probs.permute(1, 0, 2)
                results = self.model.decoder.decode_batch(log_probs_b)

                for ref, res in zip(raw_texts, results):
                    cer = calculate_cer(ref, res.kaithi_text)
                    wer = calculate_wer(ref, res.kaithi_text)
                    all_cer.append(cer)
                    all_wer.append(wer)

        avg_cer = sum(all_cer) / len(all_cer) if all_cer else 1.0
        avg_wer = sum(all_wer) / len(all_wer) if all_wer else 1.0
        avg_loss = total_loss / max(1, len(dataloader))

        return {
            "val_loss": avg_loss,
            "cer": avg_cer,
            "wer": avg_wer,
        }

    def save_checkpoint(self, path: Path | str) -> None:
        """Save trained model state."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
        logger.info(f"Model saved to {save_path}")

    def load_checkpoint(self, path: Path | str) -> None:
        """Load trained model weights."""
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {load_path}")
        self.model.load_state_dict(torch.load(load_path, map_location=self.device))
        self.model.eval()
        logger.info(f"Model loaded from {load_path}")
