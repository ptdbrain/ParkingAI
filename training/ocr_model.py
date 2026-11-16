from __future__ import annotations

import csv
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from app.recognizer import preprocess_plate_crop
from app.text import normalize_plate_text

CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class OCRCropDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """License plate crops and complete plate strings."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        split: str,
        image_height: int = 32,
        image_width: int = 160,
        max_samples: int | None = None,
    ) -> None:
        self.manifest_path = manifest_path.resolve()
        self.split = split
        self.image_height = image_height
        self.image_width = image_width
        self.char_to_index = {character: index + 1 for index, character in enumerate(CHARACTERS)}
        self.rows = self._load_rows(max_samples)
        if not self.rows:
            raise ValueError(f"No usable OCR samples found for split={split!r} in {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path, text = self.rows[index]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read OCR crop: {image_path}")
        image_tensor = torch.from_numpy(
            preprocess_plate_crop(
                image,
                image_height=self.image_height,
                image_width=self.image_width,
            )
        )
        target = torch.tensor(
            [self.char_to_index[character] for character in text],
            dtype=torch.long,
        )
        return image_tensor, target, text

    def _load_rows(self, max_samples: int | None) -> list[tuple[Path, str]]:
        rows: list[tuple[Path, str]] = []
        with self.manifest_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if (row.get("split") or "train") != self.split:
                    continue
                image_path = Path(row.get("crop_path", "")).resolve()
                text = normalize_plate_text(row.get("text", ""))
                if not image_path.exists() or not text:
                    continue
                if any(character not in self.char_to_index for character in text):
                    continue
                rows.append((image_path, text))
                if max_samples is not None and len(rows) >= max_samples:
                    break
        return rows


class CRNNOCRModel(nn.Module):
    """CNN encoder followed by a two-layer bidirectional LSTM and CTC head."""

    def __init__(self, num_classes: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.sequence = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.1,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        features = F.adaptive_avg_pool2d(features, (1, features.size(-1))).squeeze(2)
        sequence = features.permute(2, 0, 1)
        recurrent, _ = self.sequence(sequence)
        return self.classifier(recurrent).log_softmax(dim=2)


def collate_ocr_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    images = torch.stack([sample[0] for sample in batch])
    targets = torch.cat([sample[1] for sample in batch])
    target_lengths = torch.tensor([len(sample[1]) for sample in batch], dtype=torch.long)
    texts = [sample[2] for sample in batch]
    return images, targets, target_lengths, texts
