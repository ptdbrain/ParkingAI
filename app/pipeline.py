from __future__ import annotations

import logging
from time import perf_counter
from typing import Protocol

import numpy as np

from app.domain import ANPRResult, OCRResult, PersonDetection, PlateDetection, PlateRecognition, VehicleDetection

logger = logging.getLogger(__name__)


class VehicleDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[VehicleDetection]: ...


class PlateDetector(Protocol):
    backend_name: str

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        """Detect license plates in a BGR image."""


class PlateRecognizer(Protocol):
    backend_name: str

    def recognize(self, crop: np.ndarray) -> OCRResult:
        """Read one cropped license plate."""


class ANPRPipeline:
    """Two-stage license plate detection and recognition pipeline."""

    def __init__(
        self,
        detector: PlateDetector,
        recognizer: PlateRecognizer,
        *,
        crop_padding_ratio: float = 0.05,
        vehicle_detector: VehicleDetector | None = None,
    ) -> None:
        if crop_padding_ratio < 0:
            raise ValueError("crop_padding_ratio must be non-negative")
        self.detector = detector
        self.recognizer = recognizer
        self.crop_padding_ratio = crop_padding_ratio
        self.vehicle_detector = vehicle_detector
        self._vehicle_error_reported = False

    def recognize(self, image: np.ndarray) -> ANPRResult:
        if image.ndim not in {2, 3}:
            raise ValueError("image must be a grayscale or BGR numpy array")

        started_at = perf_counter()
        image_height, image_width = image.shape[:2]
        plates: list[PlateRecognition] = []
        for detection in self.detector.detect(image):
            bbox = _clamp_bbox(detection.bbox, image_width, image_height)
            if bbox is None:
                continue
            crop_bbox = _padded_bbox(
                bbox,
                image_width=image_width,
                image_height=image_height,
                padding_ratio=self.crop_padding_ratio,
            )
            x1, y1, x2, y2 = crop_bbox
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            ocr_result = self.recognizer.recognize(crop)
            plates.append(
                PlateRecognition(
                    bbox=bbox,
                    detection_confidence=round(float(detection.confidence), 6),
                    text=ocr_result.text,
                    ocr_confidence=round(float(ocr_result.confidence), 6),
                    detector_backend=self.detector.backend_name,
                    ocr_backend=self.recognizer.backend_name,
                )
            )

        vehicles = None
        people = None
        if self.vehicle_detector is not None:
            try:
                vehicles = []
                for vehicle in self.vehicle_detector.detect(image):
                    bbox = _clamp_bbox(vehicle.bbox, image_width, image_height)
                    if bbox is None or not 0 <= vehicle.confidence <= 1:
                        raise ValueError("Invalid vehicle detection")
                    vehicles.append(VehicleDetection(bbox, vehicle.confidence, vehicle.kind))
                raw_people = getattr(self.vehicle_detector, "people", None)
                if raw_people is not None:
                    people = []
                    for person in raw_people:
                        bbox = _clamp_bbox(person.bbox, image_width, image_height)
                        if bbox is None or not 0 <= person.confidence <= 1:
                            raise ValueError("Invalid person detection")
                        people.append(PersonDetection(bbox, person.confidence))
                self._vehicle_error_reported = False
            except Exception:
                vehicles = None
                people = None
                if not self._vehicle_error_reported:
                    logger.exception("Vehicle presence unavailable; empty spots cannot be confirmed")
                    self._vehicle_error_reported = True
        return ANPRResult(
            image_width=image_width,
            image_height=image_height,
            processing_ms=round((perf_counter() - started_at) * 1000, 3),
            plates=plates,
            vehicles=vehicles,
            people=people,
        )


def _clamp_bbox(bbox: list[int], image_width: int, image_height: int) -> list[int] | None:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _padded_bbox(
    bbox: list[int],
    *,
    image_width: int,
    image_height: int,
    padding_ratio: float,
) -> list[int]:
    x1, y1, x2, y2 = bbox
    padding_x = round((x2 - x1) * padding_ratio)
    padding_y = round((y2 - y1) * padding_ratio)
    return [
        max(0, x1 - padding_x),
        max(0, y1 - padding_y),
        min(image_width, x2 + padding_x),
        min(image_height, y2 + padding_y),
    ]
