from __future__ import annotations

from pathlib import Path

from scripts.prepare_plate_dataset import prepare_plate_dataset


def _write_sample(source_root: Path, split: str, name: str, labels: list[str]) -> None:
    image_dir = source_root / "images" / split
    label_dir = source_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / f"{name}.jpg").write_bytes(b"fake-jpeg")
    (label_dir / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")


def test_prepare_plate_dataset_remaps_only_license_plate_class(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    _write_sample(
        source_root,
        "train",
        "positive",
        [
            "0 0.5 0.5 0.4 0.4",
            "2 0.5 0.5 0.2 0.1",
            "7 0.3 0.3 0.1 0.1",
        ],
    )
    _write_sample(source_root, "train", "negative", ["0 0.5 0.5 0.4 0.4"])

    summary = prepare_plate_dataset(source_root, target_root, source_class_id=2)

    assert (target_root / "labels" / "train" / "positive.txt").read_text(encoding="utf-8") == (
        "0 0.5 0.5 0.2 0.1\n"
    )
    assert (target_root / "labels" / "train" / "negative.txt").read_text(encoding="utf-8") == ""
    assert (target_root / "images" / "train" / "positive.jpg").exists()
    assert summary["images"] == 2
    assert summary["plate_boxes"] == 1
    assert summary["negative_images"] == 1
    assert summary["ignored_boxes"] == 3
    assert "license_plate" in (target_root / "data.yaml").read_text(encoding="utf-8")
