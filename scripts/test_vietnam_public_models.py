"""Evaluate public models on the existing Vietnamese COCO test split without inventing OCR ground truth."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import cv2

    from app.config import Settings
    from app.factory import create_pipeline
    from app.text import normalize_plate_text
    from app.visualization import draw_recognitions
    from scripts.test_public_system import intersection_over_union

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "datasets/test/_annotations.coco.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/public_test/vietnam-coco-640")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(args.annotations.read_text())
    plate_classes = {
        c["id"] for c in annotations["categories"] if c["name"] in {"biensoxehoi", "plate", "license_plate"}
    }
    if not plate_classes:
        parser.error("No recognized plate category in this COCO file")
    boxes = defaultdict(list)
    for a in annotations["annotations"]:
        if a["category_id"] in plate_classes:
            x, y, w, h = a["bbox"]
            boxes[a["image_id"]].append([x, y, x + w, y + h])
    settings = replace(
        Settings.from_env(),
        detector_weights=ROOT / "models/public/license-plate-finetune-v1n.onnx",
        ocr_weights=ROOT / "models/public/cct_xs_v2_global.onnx",
        ocr_backend="cct-onnx",
        ocr_config=ROOT / "models/public/cct_xs_v2_global_plate_config.yaml",
        device="cpu",
    )
    pipeline = create_pipeline(settings)
    rows, timings = [], []
    true_positive, false_positive, false_negative = 0, 0, 0
    weak_count, weak_agreement = 0, 0
    for entry in annotations["images"]:
        image_path = args.annotations.parent / entry["file_name"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read test fixture: {image_path}")
        result = pipeline.recognize(image)
        timings.append(result.processing_ms)
        unused = set(range(len(result.plates)))
        matches = []
        for box in boxes[entry["id"]]:
            candidate = max(unused, key=lambda i: intersection_over_union(box, result.plates[i].bbox), default=None)
            overlap = intersection_over_union(box, result.plates[candidate].bbox) if candidate is not None else 0
            if overlap >= 0.5:
                unused.remove(candidate)
                true_positive += 1
                matches.append(result.plates[candidate])
            else:
                false_negative += 1
        false_positive += len(unused)
        filename_label = re.search(r"_(\d{2}[A-Z][A-Z0-9]{4,7})_(?:checkin|checkout)", entry["file_name"])
        weak_text = filename_label.group(1) if filename_label and len(boxes[entry["id"]]) == 1 else None
        agreement = bool(weak_text and any(normalize_plate_text(p.text) == weak_text for p in matches))
        if weak_text:
            weak_count += 1
            weak_agreement += agreement
        row = {
            "image": str(image_path.relative_to(ROOT)),
            "ground_truth_boxes": boxes[entry["id"]],
            "predictions": [
                {
                    "bbox": p.bbox,
                    "text": p.text,
                    "detection_confidence": p.detection_confidence,
                    "ocr_confidence": p.ocr_confidence,
                }
                for p in result.plates
            ],
            "filename_weak_label": weak_text,
            "filename_agreement": agreement if weak_text else None,
        }
        rows.append(row)
        if len(rows) <= 12 or (len(matches) < len(boxes[entry["id"]]) and len(list(output.glob("*.jpg"))) < 24):
            cv2.imwrite(str(output / f"{entry['id']:04d}.jpg"), draw_recognitions(image, result))
    report = {
        "images": len(rows),
        "ground_truth_plates": true_positive + false_negative,
        "detection_iou_threshold": 0.5,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": true_positive / max(1, true_positive + false_positive),
        "recall": true_positive / max(1, true_positive + false_negative),
        "mean_pipeline_ms": mean(timings),
        "filename_label_cases": weak_count,
        "filename_exact_agreements": weak_agreement,
        "filename_agreement_rate": weak_agreement / max(1, weak_count),
        "ocr_ground_truth_available": False,
        "scope": (
            "Diagnostic on existing COCO test split; filename agreement is NOT independently verified OCR accuracy"
        ),
        "source": "https://universe.roboflow.com/yolov8-test1-vxurd/bien-so-xe-3w699",
        "license": "CC BY 4.0, as declared in local dataset metadata",
        "upstream_model_training_overlap": "unknown",
        "cases": rows,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    print("Report:", output / "results.json")


if __name__ == "__main__":
    main()
