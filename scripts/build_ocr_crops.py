from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.text import normalize_plate_text  # noqa: E402


def build_ocr_crops(
    manifest_path: Path,
    output_root: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    min_text_length: int = 7,
    max_text_length: int = 10,
) -> dict[str, int]:
    """Crop labeled plates and write a clean OCR training manifest."""

    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    project_root = project_root.resolve()
    crop_root = output_root / "crops"
    output_manifest = output_root / "manifest.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    crop_root.mkdir(parents=True, exist_ok=True)

    summary = {"written": 0, "skipped": 0}
    fieldnames = ["dataset", "split", "image_path", "bbox_xywh", "text", "crop_path"]
    with manifest_path.open(newline="", encoding="utf-8") as source, output_manifest.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            text = normalize_plate_text(row.get("text", ""))
            image_path = resolve_manifest_image_path(row.get("image_path", ""), project_root)
            bbox = _parse_bbox_xywh(row.get("bbox_xywh", ""))
            if not min_text_length <= len(text) <= max_text_length:
                summary["skipped"] += 1
                continue
            if image_path is None or bbox is None:
                summary["skipped"] += 1
                continue

            with Image.open(image_path) as image:
                crop_box = _clamp_xywh_to_box(bbox, image.width, image.height)
                if crop_box is None:
                    summary["skipped"] += 1
                    continue
                split = row.get("split") or "train"
                crop_path = crop_root / split / _crop_name(row, image_path, text)
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                image.crop(crop_box).convert("RGB").save(crop_path)

            writer.writerow(
                {
                    "dataset": row.get("dataset", ""),
                    "split": split,
                    "image_path": str(image_path),
                    "bbox_xywh": row.get("bbox_xywh", ""),
                    "text": text,
                    "crop_path": str(crop_path),
                }
            )
            summary["written"] += 1
    return summary


def resolve_manifest_image_path(value: str, project_root: Path) -> Path | None:
    """Resolve current paths and legacy /edge_parking_system paths."""

    if not value:
        return None
    direct_path = Path(value)
    if direct_path.exists():
        return direct_path.resolve()

    posix_path = PurePosixPath(value.replace("\\", "/"))
    parts = list(posix_path.parts)
    if "edge_parking_system" in parts:
        marker_index = parts.index("edge_parking_system")
        candidate = project_root.joinpath(*parts[marker_index + 1 :])
        if candidate.exists():
            return candidate.resolve()
    if "dataset" in parts:
        marker_index = parts.index("dataset")
        candidate = project_root.joinpath(*parts[marker_index:])
        if candidate.exists():
            return candidate.resolve()
    return None


def _parse_bbox_xywh(value: str) -> tuple[float, float, float, float] | None:
    try:
        x, y, width, height = [float(part.strip()) for part in value.split(",")]
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _clamp_xywh_to_box(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    x, y, width, height = bbox
    left = max(0, min(round(x), image_width))
    top = max(0, min(round(y), image_height))
    right = max(0, min(round(x + width), image_width))
    bottom = max(0, min(round(y + height), image_height))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _crop_name(row: dict[str, str], image_path: Path, text: str) -> str:
    digest_source = "|".join(
        [
            row.get("dataset", ""),
            row.get("split", ""),
            str(image_path),
            row.get("bbox_xywh", ""),
            text,
        ]
    )
    digest = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()[:12]
    return f"{text}_{image_path.stem[:60]}_{digest}.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean OCR crops from the prepared OCR manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/processed/ocr/ocr_manifest.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/processed/anpr_ocr"),
    )
    parser.add_argument("--min-text-length", type=int, default=7)
    parser.add_argument("--max-text-length", type=int, default=10)
    args = parser.parse_args()
    summary = build_ocr_crops(
        manifest_path=args.manifest,
        output_root=args.output,
        min_text_length=args.min_text_length,
        max_text_length=args.max_text_length,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
