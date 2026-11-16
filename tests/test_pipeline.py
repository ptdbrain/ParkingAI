from __future__ import annotations

import numpy as np

from app.domain import OCRResult, PlateDetection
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
