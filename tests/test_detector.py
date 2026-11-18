from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.detector import UltralyticsPlateDetector, UltralyticsVehicleDetector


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


def test_vehicle_detector_rejects_plate_weights_and_only_requests_coco_vehicles(monkeypatch):
    model = FakeYOLOModel()
    model.names = {0: "license_plate"}
    with pytest.raises(ValueError, match="COCO"):
        UltralyticsVehicleDetector(Path("unused.pt"), model=model)
    model.names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    monkeypatch.setattr(FakeBoxes, "cls", ArrayValue([3]), raising=False)
    detector = UltralyticsVehicleDetector(Path("unused.pt"), model=model)
    result = detector.detect(np.zeros((80, 120, 3), np.uint8))
    assert result[0].kind == "motorcycle"
    assert set(model.calls[0]["classes"]) == {2, 3, 5, 7}


@pytest.mark.parametrize("output", [[], [object()]])
def test_missing_vehicle_model_output_cannot_be_interpreted_as_empty(output):
    model = FakeYOLOModel()
    model.names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    model.predict = lambda **kwargs: output
    detector = UltralyticsVehicleDetector(Path("unused.pt"), model=model)
    with pytest.raises(RuntimeError, match="no detection result"):
        detector.detect(np.zeros((80, 120, 3), np.uint8))
