from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from scripts.build_ocr_crops import build_ocr_crops


def test_build_ocr_crops_remaps_legacy_paths_and_filters_short_labels(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    image_path = project_root / "dataset" / "raw" / "sample.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (100, 50), color="white").save(image_path)

    manifest = project_root / "dataset" / "processed" / "ocr" / "ocr_manifest.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "split", "image_path", "bbox_xywh", "text"])
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "unit",
                "split": "train",
                "image_path": "/edge_parking_system/dataset/raw/sample.jpg",
                "bbox_xywh": "10,5,60,30",
                "text": "51A-123.45",
            }
        )
        writer.writerow(
            {
                "dataset": "unit",
                "split": "train",
                "image_path": "/edge_parking_system/dataset/raw/sample.jpg",
                "bbox_xywh": "10,5,60,30",
                "text": "12345",
            }
        )

    output_root = project_root / "dataset" / "processed" / "anpr_ocr"
    summary = build_ocr_crops(
        manifest_path=manifest,
        output_root=output_root,
        project_root=project_root,
        min_text_length=7,
    )

    rows = list(csv.DictReader((output_root / "manifest.csv").open(encoding="utf-8")))
    crop_path = Path(rows[0]["crop_path"])
    assert summary == {"written": 1, "skipped": 1}
    assert rows[0]["text"] == "51A12345"
    assert crop_path.exists()
    assert Image.open(crop_path).size == (60, 30)
