from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.domain import PersonDetection, PlateDetection, VehicleDetection


class UltralyticsPlateDetector:
    """YOLO license plate detector backed by Ultralytics."""

    backend_name = "ultralytics-yolo11"

    def __init__(
        self,
        weights_path: Path,
        *,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        device: str = "auto",
        model: Any | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.device = _normalize_device(device)
        self.model = model or self._load_model()

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        detections: list[PlateDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            coordinates = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            for bbox, confidence in zip(coordinates, confidences, strict=True):
                detections.append(
                    PlateDetection(
                        bbox=[int(round(float(value))) for value in bbox],
                        confidence=round(float(confidence), 6),
                    )
                )
        return sorted(detections, key=lambda detection: detection.confidence, reverse=True)

    def _load_model(self) -> Any:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Detector weights not found: {self.weights_path}. Train with `python training/train_detector.py`."
            )
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Ultralytics is required for detector inference. "
                "Install `requirements-inference.txt` in conda environment eps."
            ) from exc
        return YOLO(str(self.weights_path))


def _normalize_device(device: str) -> str:
    return "" if device == "auto" else device


class UltralyticsVehicleDetector(UltralyticsPlateDetector):
    """COCO vehicle presence, independent of plate visibility and vehicle identity."""

    backend_name = "ultralytics-coco-vehicle"
    classes = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if any(self.model.names.get(index) != name for index, name in self.classes.items()):
            raise ValueError("Vehicle detector requires COCO car/motorcycle/bus/truck class names")

    def detect(self, image: np.ndarray) -> list[VehicleDetection]:
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device=self.device,
            classes=([0] if self.model.names.get(0) == "person" else []) + list(self.classes),
            verbose=False,
        )
        if len(results) != 1 or getattr(results[0], "boxes", None) is None:
            raise RuntimeError("Vehicle model returned no detection result")
        detections = []
        self.people = [] if self.model.names.get(0) == "person" else None
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for bbox, confidence, category in zip(
                boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist(), strict=True
            ):
                if int(category) == 0 and self.people is not None:
                    self.people.append(PersonDetection([round(float(v)) for v in bbox], float(confidence)))
                if int(category) in self.classes:
                    detections.append(
                        VehicleDetection(
                            bbox=[round(float(value)) for value in bbox],
                            confidence=float(confidence),
                            kind=self.classes[int(category)],
                        )
                    )
        return detections
