"""Compare crop choices against upstream labels; report exploratory validation and comparison subsets separately."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def flatten_two_rows(crop):
    """Experimental row ordering, limited to square-like plates; never enabled in production by this script."""
    import cv2

    height, width = crop.shape[:2]
    if width / height >= 1.8 or height < 12:
        return crop
    top, bottom = crop[:height // 2], crop[height // 2:]
    top = cv2.resize(top, (width, bottom.shape[0]))
    return cv2.hconcat((top, bottom))


def main() -> None:
    import cv2

    from app.detector import UltralyticsPlateDetector
    from app.metrics import levenshtein_distance
    from app.pipeline import _clamp_bbox, _padded_bbox
    from app.public_ocr import CCTOnnxPlateRecognizer
    from app.text import normalize_plate_text
    from scripts.test_public_system import intersection_over_union, load_annotations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    model = CCTOnnxPlateRecognizer(
        ROOT / "models/public/cct_xs_v2_global.onnx", ROOT / "models/public/cct_xs_v2_global_plate_config.yaml",
    )
    detector = UltralyticsPlateDetector(ROOT / "models/public/license-plate-finetune-v1n.onnx", device="cpu")
    rows = []
    for group in ("br", "eu", "us"):
        paths = sorted((ROOT / "datasets/public/openalpr/endtoend" / group).glob("*.jpg"),
                       key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable image: {path}")
            detections = detector.detect(image)
            for truth in load_annotations(path.with_suffix(".txt")):
                best = max(detections, key=lambda d: intersection_over_union(d.bbox, truth["bbox"]), default=None)
                matched = best is not None and intersection_over_union(best.bbox, truth["bbox"]) >= 0.5
                rows.append({
                    "image": image, "path": str(path.relative_to(ROOT)),
                    "expected": normalize_plate_text(truth["text"]),
                    "subset": "validation" if i % 2 == 0 else "comparison", "bbox": best.bbox if matched else None,
                })
    candidates = []
    for padding in (0, 0.025, 0.05, 0.10):
        for flatten in (False, True):
            cases = []
            for row in rows:
                prediction, confidence = "", 0
                if row["bbox"] is not None:
                    image = row["image"]
                    bbox = _clamp_bbox(row["bbox"], image.shape[1], image.shape[0])
                    x1, y1, x2, y2 = _padded_bbox(
                        bbox, image_width=image.shape[1], image_height=image.shape[0], padding_ratio=padding,
                    )
                    crop = image[y1:y2, x1:x2]
                    result = model.recognize(flatten_two_rows(crop) if flatten else crop)
                    prediction, confidence = normalize_plate_text(result.text), result.confidence
                cases.append({
                    "image": row["path"], "subset": row["subset"], "expected": row["expected"],
                    "prediction": prediction, "confidence": confidence, "exact": prediction == row["expected"],
                    "edits": levenshtein_distance(prediction, row["expected"]),
                })
            metrics = {}
            for subset in ("validation", "comparison"):
                selected = [r for r in cases if r["subset"] == subset]
                metrics[subset] = {
                    "plates": len(selected), "exact": sum(r["exact"] for r in selected),
                    "cer": sum(r["edits"] for r in selected) / sum(len(r["expected"]) for r in selected),
                }
            candidates.append({"padding": padding, "flatten_two_rows": flatten, "metrics": metrics, "cases": cases})
    # Choose by validation only. Prefer the existing default on ties, and avoid optional transforms on ties.
    best = max(candidates, key=lambda c: (
        c["metrics"]["validation"]["exact"], -c["metrics"]["validation"]["cer"],
        not c["flatten_two_rows"], c["padding"] == 0.05,
    ))
    report = {
        "scope": "Exploratory split of previously inspected public diagnostic images; not an independent Vietnam test",
        "selection_rule": "Validation exact count then CER; comparison subset excluded from selection",
        "production_configuration_changed": False, "selected": {k: v for k, v in best.items() if k != "cases"},
        "candidates": candidates,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}, indent=2))


if __name__ == "__main__":
    main()
