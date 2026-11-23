from __future__ import annotations

from pathlib import Path

import pytest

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


def test_occupancy_and_enrichment_settings_from_env(monkeypatch):
    monkeypatch.setenv("CAMERA_EMPTY_CONFIRMATIONS", "7")
    monkeypatch.setenv("VEHICLE_DETECTOR_WEIGHTS", "custom/vehicle.pt")
    monkeypatch.setenv("VLM_MAX_IMAGE_SIZE", "384")
    monkeypatch.setenv("VEHICLE_ENRICHMENT_COOLDOWN", "600")
    settings = Settings.from_env()
    assert settings.camera_empty_confirmations == 7
    assert settings.vehicle_weights == Path("custom/vehicle.pt")
    assert settings.vlm_max_image_size == 384
    assert settings.enrichment_cooldown == 600
    monkeypatch.setenv("VEHICLE_DETECTOR_WEIGHTS", "")
    assert Settings.from_env().vehicle_weights is None


@pytest.mark.parametrize("arguments", [
    {"camera_empty_confirmations": 0}, {"vlm_max_image_size": 0},
    {"enrichment_cooldown": float("nan")}, {"vehicle_confidence": 2},
])
def test_invalid_occupancy_configuration_is_rejected(arguments):
    with pytest.raises(ValueError):
        Settings(**arguments)


def test_tracking_settings_from_environment(monkeypatch):
    monkeypatch.setenv("TRACKING_MAX_AGE", "4.5")
    monkeypatch.setenv("TRACKING_TRAIL_POINTS", "90")
    monkeypatch.setenv("TRACKING_MIN_HITS", "3")
    settings = Settings.from_env()
    assert (settings.tracking_max_age, settings.tracking_trail_points, settings.tracking_min_hits) == (4.5, 90, 3)


@pytest.mark.parametrize("arguments", [
    {"tracking_max_age": 0}, {"tracking_max_age": float("nan")}, {"tracking_max_age": 61},
    {"tracking_trail_points": 0}, {"tracking_trail_points": 513}, {"tracking_min_hits": 0},
])
def test_invalid_tracking_settings_rejected(arguments):
    with pytest.raises(ValueError):
        Settings(**arguments)
