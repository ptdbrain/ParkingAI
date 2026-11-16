from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DetectorTrainConfig:
    data: Path = Path("dataset/processed/anpr_detection/data.yaml")
    base_model: str = "yolo11n.pt"
    output_dir: Path = Path("runs/detector")
    export_dir: Path = Path("models/detector")
    run_name: str = "yolo11n_license_plate"
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    patience: int = 20
    workers: int = 4
    device: str = "auto"


def build_train_arguments(config: DetectorTrainConfig) -> dict[str, Any]:
    return {
        "data": str(config.data),
        "epochs": config.epochs,
        "imgsz": config.image_size,
        "batch": config.batch_size,
        "patience": config.patience,
        "workers": config.workers,
        "device": "" if config.device == "auto" else config.device,
        "project": str(config.output_dir),
        "name": config.run_name,
        "exist_ok": True,
        "pretrained": True,
        "single_cls": True,
        "plots": True,
    }


def train_detector(config: DetectorTrainConfig) -> Path:
    if not config.data.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {config.data}. "
            "Run `python scripts/prepare_plate_dataset.py` first."
        )
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Ultralytics is required for detector training. "
            "Install `requirements-inference.txt` in conda environment eps."
        ) from exc

    model = YOLO(config.base_model)
    model.train(**build_train_arguments(config))
    run_dir = config.output_dir / config.run_name
    best_source = run_dir / "weights" / "best.pt"
    if not best_source.exists():
        raise FileNotFoundError(f"Ultralytics did not produce expected weights: {best_source}")

    config.export_dir.mkdir(parents=True, exist_ok=True)
    best_target = config.export_dir / "best.pt"
    shutil.copy2(best_source, best_target)

    validation_model = YOLO(str(best_target))
    metrics = validation_model.val(
        data=str(config.data),
        split="test",
        imgsz=config.image_size,
        device="" if config.device == "auto" else config.device,
        plots=True,
    )
    metric_payload = {
        "precision": _metric_value(metrics, "box.mp"),
        "recall": _metric_value(metrics, "box.mr"),
        "map50": _metric_value(metrics, "box.map50"),
        "map50_95": _metric_value(metrics, "box.map"),
        "weights": str(best_target),
    }
    (config.export_dir / "metrics.json").write_text(
        json.dumps(metric_payload, indent=2),
        encoding="utf-8",
    )
    return best_target


def _metric_value(metrics: Any, attribute_path: str) -> float | None:
    value = metrics
    for attribute in attribute_path.split("."):
        value = getattr(value, attribute, None)
        if value is None:
            return None
    return round(float(value), 6)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n for one-class license plate detection.")
    parser.add_argument("--data", type=Path, default=DetectorTrainConfig.data)
    parser.add_argument("--base-model", default=DetectorTrainConfig.base_model)
    parser.add_argument("--output-dir", type=Path, default=DetectorTrainConfig.output_dir)
    parser.add_argument("--export-dir", type=Path, default=DetectorTrainConfig.export_dir)
    parser.add_argument("--epochs", type=int, default=DetectorTrainConfig.epochs)
    parser.add_argument("--imgsz", type=int, default=DetectorTrainConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=DetectorTrainConfig.batch_size)
    parser.add_argument("--patience", type=int, default=DetectorTrainConfig.patience)
    parser.add_argument("--workers", type=int, default=DetectorTrainConfig.workers)
    parser.add_argument("--device", default=DetectorTrainConfig.device)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    best_weights = train_detector(
        DetectorTrainConfig(
            data=args.data,
            base_model=args.base_model,
            output_dir=args.output_dir,
            export_dir=args.export_dir,
            epochs=args.epochs,
            image_size=args.imgsz,
            batch_size=args.batch_size,
            patience=args.patience,
            workers=args.workers,
            device=args.device,
        )
    )
    print(f"best_weights={best_weights}")


if __name__ == "__main__":
    main()
