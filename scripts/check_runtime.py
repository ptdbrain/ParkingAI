"""Verify configured inference backends without changing parking data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reid", action="store_true")
    parser.add_argument("--anpr", action="store_true")
    parser.add_argument("--vlm", action="store_true")
    parser.add_argument("--image", type=Path, help="A vehicle image; otherwise use a blank transport-test image")
    args = parser.parse_args()
    if not any((args.reid, args.anpr, args.vlm)):
        parser.error("Select --reid, --anpr, and/or --vlm")
    import cv2
    import numpy as np

    from app.config import Settings
    from app.intelligence import OllamaVehicleDescriber, VehicleReIdentifier

    settings = Settings.from_env()
    image = cv2.imread(str(args.image)) if args.image else np.full((208, 208, 3), 128, np.uint8)
    if image is None:
        parser.error("Unable to read --image")
    if image.shape[0] * image.shape[1] > settings.max_image_pixels:
        parser.error("Image exceeds ANPR_MAX_IMAGE_PIXELS")
    checks = []
    if args.reid:
        checks.append(("Re-ID", lambda: {"dimensions": len(VehicleReIdentifier(settings.reid_weights).embed(image))}))
    if args.anpr:

        def check_anpr():
            from app.factory import create_pipeline

            return create_pipeline(settings).recognize(image).to_dict()

        checks.append(("ANPR", check_anpr))
    if args.vlm:
        checks.append(("VLM", lambda: OllamaVehicleDescriber(settings).describe(image)))
    failures = 0
    for name, check in checks:
        started = perf_counter()
        try:
            result = check()
            print(f"{name}: OK ({(perf_counter() - started) * 1000:.0f} ms) {result}")
        except Exception as exc:
            print(f"{name}: FAILED ({type(exc).__name__})", file=sys.stderr)
            failures += 1
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
