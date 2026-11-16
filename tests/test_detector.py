from __future__ import annotations

from pathlib import Path

import numpy as np

from app.detector import UltralyticsPlateDetector


class ArrayValue:
    def __init__(self, value: list[object]) -> None:
        self.value = value

    def cpu(self) -> ArrayValue:
        return self

    def tolist(self) -> list[object]:
        return self.value


class FakeBoxes:
    xyxy = ArrayValue([[10.2, 20.4, 100.8, 60.1]])
    conf = ArrayValue([0.93456])


class FakeResult:
    boxes = FakeBoxes()


class FakeYOLOModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def predict(self, **kwargs: object) -> list[FakeResult]:
        self.calls.append(kwargs)
        return [FakeResult()]


def test_ultralytics_detector_converts_predictions_to_domain_objects() -> None:
    model = FakeYOLOModel()
    detector = UltralyticsPlateDetector(
        weights_path=Path("unused.pt"),
        confidence_threshold=0.3,
        image_size=640,
        device="cpu",
        model=model,
    )

    detections = detector.detect(np.zeros((80, 120, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].bbox == [10, 20, 101, 60]
    assert detections[0].confidence == 0.93456
    assert model.calls[0]["conf"] == 0.3
    assert model.calls[0]["imgsz"] == 640
    assert model.calls[0]["device"] == "cpu"
