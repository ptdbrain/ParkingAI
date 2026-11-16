from __future__ import annotations

from pathlib import Path

from app.config import Settings


def test_settings_read_model_paths_and_thresholds_from_environment(monkeypatch: object) -> None:
    monkeypatch.setenv("ANPR_DETECTOR_WEIGHTS", "custom/detector.pt")
    monkeypatch.setenv("ANPR_OCR_WEIGHTS", "custom/ocr.pt")
    monkeypatch.setenv("ANPR_DETECTION_CONFIDENCE", "0.42")
    monkeypatch.setenv("ANPR_DEVICE", "cpu")

    settings = Settings.from_env()

    assert settings.detector_weights == Path("custom/detector.pt")
    assert settings.ocr_weights == Path("custom/ocr.pt")
    assert settings.detection_confidence == 0.42
    assert settings.device == "cpu"
