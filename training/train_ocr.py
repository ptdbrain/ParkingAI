from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.metrics import recognition_metrics  # noqa: E402
from app.text import decode_ctc  # noqa: E402


@dataclass(slots=True)
class OCRTrainConfig:
    manifest: Path = Path("dataset/processed/anpr_ocr/manifest.csv")
    output_dir: Path = Path("models/ocr")
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    image_width: int = 160
    image_height: int = 32
    hidden_size: int = 128
    workers: int = 0
    device: str = "auto"
    max_train_samples: int | None = None
    max_valid_samples: int | None = None


def is_better_metrics(
    current: dict[str, float | int],
    best: dict[str, float | int],
) -> bool:
    """Compare OCR checkpoints by exact accuracy, character accuracy, then loss."""

    current_key = (
        float(current["exact_match_accuracy"]),
        float(current["character_accuracy"]),
        -float(current["valid_loss"]),
    )
    best_key = (
        float(best["exact_match_accuracy"]),
        float(best["character_accuracy"]),
        -float(best["valid_loss"]),
    )
    return current_key > best_key


def train_ocr(config: OCRTrainConfig) -> Path:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is required for OCR training. "
            "Install `requirements-inference.txt` in conda environment eps."
        ) from exc

    from training.ocr_model import CHARACTERS, CRNNOCRModel, OCRCropDataset, collate_ocr_batch

    if not config.manifest.exists():
        raise FileNotFoundError(
            f"OCR manifest not found: {config.manifest}. "
            "Run `python scripts/build_ocr_crops.py` first."
        )

    device = _select_device(config.device, torch)
    train_dataset = OCRCropDataset(
        config.manifest,
        split="train",
        image_height=config.image_height,
        image_width=config.image_width,
        max_samples=config.max_train_samples,
    )
    valid_dataset = OCRCropDataset(
        config.manifest,
        split="val",
        image_height=config.image_height,
        image_width=config.image_width,
        max_samples=config.max_valid_samples,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        collate_fn=collate_ocr_batch,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        collate_fn=collate_ocr_batch,
    )

    model = CRNNOCRModel(
        num_classes=len(CHARACTERS) + 1,
        hidden_size=config.hidden_size,
    ).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = config.output_dir / "crnn_best.pt"
    last_path = config.output_dir / "crnn_last.pt"
    best_metrics: dict[str, float | int] = {
        "exact_match_accuracy": -1.0,
        "character_accuracy": -1.0,
        "valid_loss": float("inf"),
    }
    history: list[dict[str, float | int]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss = _run_training_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            torch=torch,
        )
        valid_loss, predictions, targets = _run_validation_epoch(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            device=device,
            torch=torch,
            characters=CHARACTERS,
        )
        metrics = recognition_metrics(predictions, targets)
        epoch_metrics: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "valid_loss": round(valid_loss, 6),
            **metrics,
        }
        history.append(epoch_metrics)
        scheduler.step(float(metrics["exact_match_accuracy"]))
        _save_checkpoint(last_path, model, config, epoch_metrics, CHARACTERS, torch)
        if is_better_metrics(epoch_metrics, best_metrics):
            best_metrics = epoch_metrics
            _save_checkpoint(best_path, model, config, epoch_metrics, CHARACTERS, torch)
        print(json.dumps(epoch_metrics))

    report = {
        "best": best_metrics,
        "history": history,
        "checkpoint": str(best_path),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
    }
    (config.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return best_path


def _run_training_epoch(
    *,
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    device: Any,
    torch: Any,
) -> float:
    model.train()
    total_loss = 0.0
    batch_count = 0
    for images, targets, target_lengths, _texts in loader:
        images = images.to(device)
        targets = targets.to(device)
        log_probabilities = model(images)
        input_lengths = torch.full(
            (images.size(0),),
            log_probabilities.size(0),
            dtype=torch.long,
        )
        loss = criterion(log_probabilities, targets, input_lengths, target_lengths)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        batch_count += 1
    return total_loss / max(batch_count, 1)


def _run_validation_epoch(
    *,
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    torch: Any,
    characters: str,
) -> tuple[float, list[str], list[str]]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    targets_text: list[str] = []
    with torch.inference_mode():
        for images, targets, target_lengths, texts in loader:
            images = images.to(device)
            targets = targets.to(device)
            log_probabilities = model(images)
            input_lengths = torch.full(
                (images.size(0),),
                log_probabilities.size(0),
                dtype=torch.long,
            )
            loss = criterion(log_probabilities, targets, input_lengths, target_lengths)
            total_loss += float(loss.detach().cpu())
            batch_count += 1

            probabilities = log_probabilities.exp()
            best_probabilities, best_indices = probabilities.max(dim=2)
            for batch_index in range(images.size(0)):
                decoded = decode_ctc(
                    best_indices[:, batch_index].detach().cpu().tolist(),
                    best_probabilities[:, batch_index].detach().cpu().tolist(),
                    characters,
                )
                predictions.append(decoded.text)
            targets_text.extend(texts)
    return total_loss / max(batch_count, 1), predictions, targets_text


def _save_checkpoint(
    path: Path,
    model: Any,
    config: OCRTrainConfig,
    metrics: dict[str, float | int],
    characters: str,
    torch: Any,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "characters": characters,
            "blank_index": 0,
            "image_width": config.image_width,
            "image_height": config.image_height,
            "hidden_size": config.hidden_size,
            "metrics": metrics,
        },
        path,
    )


def _select_device(device: str, torch: Any) -> Any:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CRNN-BiLSTM-CTC license plate OCR.")
    parser.add_argument("--manifest", type=Path, default=OCRTrainConfig.manifest)
    parser.add_argument("--output-dir", type=Path, default=OCRTrainConfig.output_dir)
    parser.add_argument("--epochs", type=int, default=OCRTrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=OCRTrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=OCRTrainConfig.learning_rate)
    parser.add_argument("--image-width", type=int, default=OCRTrainConfig.image_width)
    parser.add_argument("--image-height", type=int, default=OCRTrainConfig.image_height)
    parser.add_argument("--hidden-size", type=int, default=OCRTrainConfig.hidden_size)
    parser.add_argument("--workers", type=int, default=OCRTrainConfig.workers)
    parser.add_argument("--device", default=OCRTrainConfig.device)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    best_checkpoint = train_ocr(
        OCRTrainConfig(
            manifest=args.manifest,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            image_width=args.image_width,
            image_height=args.image_height,
            hidden_size=args.hidden_size,
            workers=args.workers,
            device=args.device,
            max_train_samples=args.max_train_samples,
            max_valid_samples=args.max_valid_samples,
        )
    )
    print(f"best_checkpoint={best_checkpoint}")


if __name__ == "__main__":
    main()
