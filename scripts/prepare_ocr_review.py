"""Prepare COCO plate crops for human review; predictions never populate ground-truth labels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_asset(root: Path, relative: str, content: bytes) -> str:
    path = root / relative
    digest = hashlib.sha256(content).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing review asset changed: {relative}")
    else:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            os.replace(temporary, path)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
    return digest


def prepare_samples(annotations: Path, media_root: Path, *, dataset: str, split: str) -> list[dict]:
    """Use COCO boxes only, preserving the source split and leaving every OCR label pending."""
    from app.ocr_review import SPLITS

    if split not in SPLITS or not dataset.strip() or len(dataset) > 100:
        raise ValueError("Provide a dataset name and train/validation/test split")
    data = json.loads(annotations.read_text())
    classes = {c["id"] for c in data["categories"] if c["name"] in {"biensoxehoi", "plate", "license_plate"}}
    if not classes:
        raise ValueError("No plate category in the COCO annotations")
    images = {image["id"]: image for image in data["images"]}
    samples, seen = [], set()
    source_root = annotations.parent.resolve()
    for annotation in data["annotations"]:
        if annotation["category_id"] not in classes:
            continue
        image_info = images[annotation["image_id"]]
        source = (source_root / image_info["file_name"]).resolve()
        if not source.is_relative_to(source_root) or not source.is_file():
            raise ValueError("COCO image must be inside its annotation directory")
        raw = source.read_bytes()
        group = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as original:
            if original.width * original.height > 20_000_000:
                raise ValueError("Review source image exceeds twenty million pixels")
            image = original.convert("RGB")
        x, y, width, height = annotation["bbox"]
        if not all(math.isfinite(v) for v in (x, y, width, height)) or min(width, height) <= 0:
            raise ValueError("Invalid COCO bounding box")
        bbox = [
            max(0, math.floor(x)),
            max(0, math.floor(y)),
            min(image.width, math.ceil(x + width)),
            min(image.height, math.ceil(y + height)),
        ]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError("COCO plate box is outside the image")
        sample_id = hashlib.sha256(f"{group}:{bbox}".encode()).hexdigest()
        if sample_id in seen:
            continue
        seen.add(sample_id)
        original_path, crop_path = f"originals/{group}.png", f"crops/{sample_id}.png"
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        original_sha = write_asset(media_root, original_path, encoded.getvalue())
        encoded = io.BytesIO()
        image.crop(tuple(bbox)).save(encoded, format="PNG")
        crop_sha = write_asset(media_root, crop_path, encoded.getvalue())
        samples.append(
            {
                "sample_id": sample_id,
                "dataset": dataset,
                "group_id": group,
                "split": split,
                "original_path": original_path,
                "crop_path": crop_path,
                "original_sha256": original_sha,
                "crop_sha256": crop_sha,
                "bbox": bbox,
                "source": image_info["file_name"],
            }
        )
    if not samples:
        raise ValueError("No plate crops to review")
    return samples


def main() -> None:
    from dotenv import load_dotenv

    from app.config import Settings
    from app.ocr_review import OCRReviewStore
    from app.parking import ParkingStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "datasets/test/_annotations.coco.json")
    parser.add_argument("--dataset", default="vietnam-coco-test")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--predict", action="store_true", help="Store model suggestions separately from labels")
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False)
    settings = Settings.from_env()
    review = OCRReviewStore(
        ParkingStore(args.database or settings.parking_database_path), args.media_root or settings.ocr_review_root
    )
    samples = prepare_samples(args.annotations, review.media_root, dataset=args.dataset, split=args.split)
    result = review.import_samples(samples)
    if args.predict:
        import cv2

        from app.factory import create_recognizer

        recognizer = create_recognizer(settings)
        fingerprint = hashlib.sha256(settings.ocr_weights.read_bytes()).hexdigest()
        if settings.ocr_config:
            fingerprint += ":" + hashlib.sha256(settings.ocr_config.read_bytes()).hexdigest()
        for sample in samples:
            image = cv2.imread(str(review.image_path(sample["sample_id"], "crop")))
            prediction = recognizer.recognize(image)
            review.predict(
                sample["sample_id"],
                model=settings.ocr_backend + "@" + fingerprint,
                text=prediction.text,
                confidence=prediction.confidence,
            )
    print(
        json.dumps({**result, "samples": len(samples), "labels_auto_created": 0, "summary": review.summary()}, indent=2)
    )


if __name__ == "__main__":
    main()
