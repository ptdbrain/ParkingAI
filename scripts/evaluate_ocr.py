"""Evaluate verified OCR labels on fixed plate crops; refuse unreviewed test sets by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate_snapshot(snapshot: dict, *, allow_partial: bool = False) -> tuple[list[dict], dict]:
    """Check review provenance before loading a checkpoint or performing any inference."""
    from app.ocr_review import SPLITS, STATUSES, dataset_fingerprint

    if snapshot.get("schema_version") != 1 or snapshot.get("split") not in SPLITS:
        raise ValueError("Unsupported OCR dataset snapshot")
    samples = snapshot["samples"]
    if not samples or len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Dataset must contain unique sample IDs")
    if dataset_fingerprint(samples) != snapshot["fingerprint"]:
        raise ValueError("Dataset fingerprint mismatch; export a new snapshot after reviewing labels")
    if any(row["status"] not in STATUSES or row["split"] != snapshot["split"] for row in samples):
        raise ValueError("Inconsistent split or review status")
    counts = {status: sum(row["status"] == status for row in samples) for status in sorted(STATUSES)}
    if counts["pending"] and not allow_partial:
        raise ValueError(
            f"{counts['pending']} samples still need human review; use --allow-partial for diagnostics only"
        )
    eligible = [row for row in samples if row["status"] == "reviewed"]
    if not eligible:
        raise ValueError("No reviewed readable labels; predictions alone cannot be evaluated as ground truth")
    return eligible, counts


def evaluate_snapshot(
    snapshot: dict, media_root: Path, recognizer, *, confidence: float = 0.7, allow_partial: bool = False
) -> dict:
    """Evaluate supplied, reviewed ground truth; never read model suggestions as labels."""
    import cv2
    import numpy as np

    from app.metrics import levenshtein_distance
    from app.text import normalize_plate_text

    eligible, counts = validate_snapshot(snapshot, allow_partial=allow_partial)
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between zero and one")
    media_root = media_root.resolve()
    cases, timings = [], []
    for row in eligible:
        expected = row.get("text")
        if (
            not isinstance(expected, str)
            or not re.fullmatch(r"[A-Z0-9]{5,12}", expected)
            or not row.get("reviewed_by")
            or not row.get("reviewed_at")
            or row.get("revision", 0) < 1
        ):
            raise ValueError("A reviewed sample needs a valid label and reviewer provenance")
        path = (media_root / row["crop_path"]).resolve()
        if Path(row["crop_path"]).is_absolute() or not path.is_relative_to(media_root) or not path.is_file():
            raise ValueError("Plate crop is missing or outside the review media root")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["crop_sha256"]:
            raise ValueError(f"Crop checksum changed: {row['sample_id']}")
        image = cv2.imread(str(path))
        if image is None or image.shape[0] * image.shape[1] > 20_000_000:
            raise ValueError("Invalid or oversized plate crop")
        start = perf_counter()
        prediction = recognizer.recognize(image)
        timings.append((perf_counter() - start) * 1000)
        if not math.isfinite(prediction.confidence) or not 0 <= prediction.confidence <= 1:
            raise ValueError("Invalid OCR prediction confidence")
        text = normalize_plate_text(prediction.text)
        cases.append(
            {
                "sample_id": row["sample_id"],
                "crop_path": row["crop_path"],
                "expected": expected,
                "prediction": text,
                "confidence": prediction.confidence,
                "exact": text == expected,
                "accepted": bool(text) and prediction.confidence >= confidence,
                "edits": levenshtein_distance(text, expected),
                "inference_ms": round(timings[-1], 3),
            }
        )
    accepted = [row for row in cases if row["accepted"]]
    exact = sum(row["exact"] for row in cases)
    false_accepts = sum(not row["exact"] for row in accepted)
    return {
        "schema_version": 1,
        "scope": "Ground-truth plate crops only; not detector or parking authorization accuracy",
        "dataset_fingerprint": snapshot["fingerprint"],
        "split": snapshot["split"],
        "review_counts": counts,
        "partial": counts["pending"] > 0,
        "samples": len(cases),
        "exact_match_accuracy": exact / len(cases),
        "exact_matches": exact,
        "character_error_rate": sum(row["edits"] for row in cases) / sum(len(row["expected"]) for row in cases),
        "ocr_confidence_threshold": confidence,
        "accepted": len(accepted),
        "false_accepts": false_accepts,
        "acceptance_precision": (len(accepted) - false_accepts) / len(accepted) if accepted else None,
        "correct_but_rejected": sum(row["exact"] and not row["accepted"] for row in cases),
        "mean_inference_ms": mean(timings),
        "p95_inference_ms": float(np.percentile(timings, 95)),
        "cases": cases,
    }


def compare_reports(current: dict, baseline: dict) -> dict:
    if (
        current["dataset_fingerprint"] != baseline["dataset_fingerprint"]
        or current["split"] != baseline["split"]
        or current["ocr_confidence_threshold"] != baseline["ocr_confidence_threshold"]
    ):
        raise ValueError("Baseline comparison requires the same dataset fingerprint, split and confidence threshold")
    before = {row["sample_id"]: row for row in baseline["cases"]}
    if set(before) != {row["sample_id"] for row in current["cases"]}:
        raise ValueError("Baseline comparison requires the same evaluated samples")
    return {
        "exact_match_delta": current["exact_match_accuracy"] - baseline["exact_match_accuracy"],
        "cer_delta": current["character_error_rate"] - baseline["character_error_rate"],
        "fixed": [
            row["sample_id"] for row in current["cases"] if row["exact"] and not before[row["sample_id"]]["exact"]
        ],
        "regressed": [
            row["sample_id"] for row in current["cases"] if not row["exact"] and before[row["sample_id"]]["exact"]
        ],
    }


def main() -> None:
    from dataclasses import replace

    from dotenv import load_dotenv

    from app.config import Settings
    from app.factory import create_recognizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON snapshot exported from the review workspace")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--backend", choices=["crnn", "cct-onnx"])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a fresh output directory")
    load_dotenv(args.env_file, override=False)
    settings = Settings.from_env()
    settings = replace(
        settings,
        ocr_weights=args.weights or settings.ocr_weights,
        ocr_config=args.config or settings.ocr_config,
        ocr_backend=args.backend or settings.ocr_backend,
    )
    snapshot = json.loads(args.manifest.read_text())
    try:
        validate_snapshot(snapshot, allow_partial=args.allow_partial)
        started = perf_counter()
        recognizer = create_recognizer(settings)
        load_ms = (perf_counter() - started) * 1000
        report = evaluate_snapshot(
            snapshot,
            args.media_root or Path(snapshot["media_root"]),
            recognizer,
            confidence=settings.ocr_confidence,
            allow_partial=args.allow_partial,
        )
        report["model"] = {
            "backend": settings.ocr_backend,
            "weights_sha256": hashlib.sha256(settings.ocr_weights.read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256(settings.ocr_config.read_bytes()).hexdigest()
            if settings.ocr_config and settings.ocr_backend == "cct-onnx"
            else None,
            "load_ms": load_ms,
        }
        if args.baseline:
            report["comparison"] = compare_reports(report, json.loads(args.baseline.read_text()))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
