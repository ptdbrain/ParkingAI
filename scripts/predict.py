from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.factory import create_pipeline  # noqa: E402
from app.visualization import draw_recognitions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and read license plates in one image.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/result.jpg"))
    parser.add_argument("--detector-weights", type=Path, default=None)
    parser.add_argument("--ocr-weights", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    settings = Settings(
        detector_weights=args.detector_weights or settings.detector_weights,
        ocr_weights=args.ocr_weights or settings.ocr_weights,
        detection_confidence=settings.detection_confidence,
        detector_image_size=settings.detector_image_size,
        crop_padding_ratio=settings.crop_padding_ratio,
        device=args.device or settings.device,
    )
    image = cv2.imread(str(args.source))
    if image is None:
        raise FileNotFoundError(f"Unable to read source image: {args.source}")

    result = create_pipeline(settings).recognize(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), draw_recognitions(image, result))
    print(json.dumps(result.to_dict(), indent=2))
    print(f"annotated_image={args.output}")


if __name__ == "__main__":
    main()
