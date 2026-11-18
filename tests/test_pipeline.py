from __future__ import annotations

import numpy as np
import pytest

from app.domain import OCRResult, PlateDetection, VehicleDetection
from app.pipeline import ANPRPipeline


class StaticDetector:
    backend_name = "unit-detector"

    def detect(self, image: np.ndarray) -> list[PlateDetection]:
        return [
            PlateDetection(
                bbox=[2, 1, 8, 5],
                confidence=0.92,
            )
        ]


class RecordingRecognizer:
    backend_name = "unit-ocr"

    def __init__(self) -> None:
        self.crop_shapes: list[tuple[int, ...]] = []

    def recognize(self, crop: np.ndarray) -> OCRResult:
        self.crop_shapes.append(crop.shape)
        return OCRResult(text="51A12345", confidence=0.87)


def test_pipeline_detects_crops_and_reads_plate() -> None:
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    recognizer = RecordingRecognizer()
    pipeline = ANPRPipeline(
        detector=StaticDetector(),
        recognizer=recognizer,
        crop_padding_ratio=0.0,
    )

    result = pipeline.recognize(image)

    assert result.image_width == 10
    assert result.image_height == 6
    assert len(result.plates) == 1
    plate = result.plates[0]
    assert plate.bbox == [2, 1, 8, 5]
    assert plate.detection_confidence == 0.92
    assert plate.text == "51A12345"
    assert plate.ocr_confidence == 0.87
    assert plate.detector_backend == "unit-detector"
    assert plate.ocr_backend == "unit-ocr"
    assert recognizer.crop_shapes == [(4, 6, 3)]


def test_pipeline_clamps_padded_crop_to_image_boundaries() -> None:
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    recognizer = RecordingRecognizer()
    pipeline = ANPRPipeline(
        detector=StaticDetector(),
        recognizer=recognizer,
        crop_padding_ratio=0.5,
    )

    pipeline.recognize(image)

    assert recognizer.crop_shapes == [(6, 10, 3)]


@pytest.mark.parametrize("behavior", ["empty", "present", "failed", "invalid"])
def test_vehicle_presence_distinguishes_absence_from_failure(behavior):
    class Vehicles:
        def detect(self, image):
            if behavior == "failed":
                raise RuntimeError("detector unavailable")
            if behavior == "empty":
                return []
            return [VehicleDetection([0, 0, 10, 6], 0.9 if behavior == "present" else float("nan"), "car")]

    pipeline = ANPRPipeline(StaticDetector(), RecordingRecognizer(), vehicle_detector=Vehicles())
    result = pipeline.recognize(np.zeros((6, 10, 3), np.uint8))
    assert result.plates[0].text == "51A12345"
    if behavior in {"failed", "invalid"}:
        assert result.vehicles is None
    elif behavior == "empty":
        assert result.vehicles == []
    else:
        assert result.vehicles[0].kind == "car"
