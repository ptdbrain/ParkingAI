from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def prepare_plate_dataset(
    source_root: Path,
    target_root: Path,
    *,
    source_class_id: int = 2,
) -> dict[str, int]:
    """Create a one-class YOLO dataset while retaining negative images."""

    source_root = source_root.resolve()
    target_root = target_root.resolve()
    summary = {
        "images": 0,
        "plate_boxes": 0,
        "negative_images": 0,
        "ignored_boxes": 0,
    }

    for split in SPLITS:
        source_images = source_root / "images" / split
        source_labels = source_root / "labels" / split
        target_images = target_root / "images" / split
        target_labels = target_root / "labels" / split
        target_images.mkdir(parents=True, exist_ok=True)
        target_labels.mkdir(parents=True, exist_ok=True)
        if not source_images.exists():
            continue

        for image_path in sorted(source_images.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = source_labels / f"{image_path.stem}.txt"
            remapped_labels: list[str] = []
            if label_path.exists():
                for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = raw_line.split()
                    if len(parts) != 5:
                        summary["ignored_boxes"] += 1
                        continue
                    try:
                        class_id = int(parts[0])
                        coordinates = [float(value) for value in parts[1:]]
                    except ValueError:
                        summary["ignored_boxes"] += 1
                        continue
                    if class_id != source_class_id:
                        summary["ignored_boxes"] += 1
                        continue
                    if not all(0.0 <= value <= 1.0 for value in coordinates):
                        summary["ignored_boxes"] += 1
                        continue
                    remapped_labels.append("0 " + " ".join(parts[1:]))

            shutil.copy2(image_path, target_images / image_path.name)
            output_label = target_labels / f"{image_path.stem}.txt"
            output_label.write_text(
                "".join(f"{label}\n" for label in remapped_labels),
                encoding="utf-8",
            )
            summary["images"] += 1
            summary["plate_boxes"] += len(remapped_labels)
            if not remapped_labels:
                summary["negative_images"] += 1

    target_root.mkdir(parents=True, exist_ok=True)
    yaml_lines = [
        f"path: {target_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: license_plate",
        "",
    ]
    (target_root / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")
    (target_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Remap a multi-class YOLO dataset to one license_plate class.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("dataset/processed/detection"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/processed/anpr_detection"),
    )
    parser.add_argument("--source-class-id", type=int, default=2)
    args = parser.parse_args()
    summary = prepare_plate_dataset(
        source_root=args.source,
        target_root=args.output,
        source_class_id=args.source_class_id,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
