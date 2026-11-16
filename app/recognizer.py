from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain import OCRResult
from app.text import decode_ctc


def preprocess_plate_crop(
    crop: np.ndarray,
    *,
    image_height: int = 32,
    image_width: int = 160,
) -> np.ndarray:
    """Resize a plate without stretching and normalize it to [-1, 1]."""

    if crop.size == 0:
        raise ValueError("plate crop is empty")
    if crop.ndim == 3:
        grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 2:
        grayscale = crop
    else:
        raise ValueError("plate crop must be grayscale or BGR")

    source_height, source_width = grayscale.shape[:2]
    scale = min(image_width / source_width, image_height / source_height)
    resized_width = max(1, min(image_width, round(source_width * scale)))
    resized_height = max(1, min(image_height, round(source_height * scale)))
    resized = cv2.resize(
        grayscale,
        (resized_width, resized_height),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )

    canvas = np.full((image_height, image_width), 255, dtype=np.uint8)
    offset_x = (image_width - resized_width) // 2
    offset_y = (image_height - resized_height) // 2
    canvas[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized
    normalized = canvas.astype(np.float32) / 127.5 - 1.0
    return normalized[np.newaxis, :, :]


class CRNNPlateRecognizer:
    """CRNN-BiLSTM-CTC recognizer loaded from a local checkpoint."""

    backend_name = "crnn-ctc"

    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "auto",
        model: Any | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.torch = self._import_torch()
        self.device = self._select_device(device)
        loaded_checkpoint = checkpoint or self._load_checkpoint()
        self.characters = str(loaded_checkpoint["characters"])
        self.blank_index = int(loaded_checkpoint.get("blank_index", 0))
        self.image_width = int(loaded_checkpoint.get("image_width", 160))
        self.image_height = int(loaded_checkpoint.get("image_height", 32))
        self.model = model or self._build_model(loaded_checkpoint)
        self.model.to(self.device)
        self.model.eval()

    def recognize(self, crop: np.ndarray) -> OCRResult:
        processed = preprocess_plate_crop(
            crop,
            image_height=self.image_height,
            image_width=self.image_width,
        )
        tensor = self.torch.from_numpy(processed).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            log_probabilities = self.model(tensor)
            probabilities = log_probabilities.exp()
            best_probabilities, best_indices = probabilities.max(dim=2)

        decoded = decode_ctc(
            best_indices[:, 0].detach().cpu().tolist(),
            best_probabilities[:, 0].detach().cpu().tolist(),
            self.characters,
            blank_index=self.blank_index,
        )
        return OCRResult(text=decoded.text, confidence=decoded.confidence)

    def _import_torch(self) -> Any:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PyTorch is required for CRNN inference. "
                "Install `requirements-inference.txt` in conda environment eps."
            ) from exc
        return torch

    def _load_checkpoint(self) -> dict[str, Any]:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"OCR weights not found: {self.weights_path}. "
                "Train with `python training/train_ocr.py`."
            )
        return self.torch.load(self.weights_path, map_location="cpu", weights_only=False)

    def _build_model(self, checkpoint: dict[str, Any]) -> Any:
        from training.ocr_model import CRNNOCRModel

        model = CRNNOCRModel(
            num_classes=len(self.characters) + 1,
            hidden_size=int(checkpoint.get("hidden_size", 128)),
        )
        model.load_state_dict(checkpoint["model_state"])
        return model

    def _select_device(self, device: str) -> Any:
        if device == "auto":
            device = "cuda" if self.torch.cuda.is_available() else "cpu"
        if device == "cuda" and not self.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return self.torch.device(device)
