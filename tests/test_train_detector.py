from __future__ import annotations

from pathlib import Path

from training.train_detector import DetectorTrainConfig, build_train_arguments


def test_build_train_arguments_uses_plate_dataset_and_stable_run_name() -> None:
    config = DetectorTrainConfig(
        data=Path("dataset/processed/anpr_detection/data.yaml"),
        epochs=25,
        batch_size=8,
        device="cpu",
    )

    arguments = build_train_arguments(config)

    assert arguments["data"] == str(config.data)
    assert arguments["epochs"] == 25
    assert arguments["batch"] == 8
    assert arguments["device"] == "cpu"
    assert arguments["name"] == "yolo11n_license_plate"
