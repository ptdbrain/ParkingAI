from __future__ import annotations

import cv2
import numpy as np

from app.domain import ANPRResult


def draw_recognitions(image: np.ndarray, result: ANPRResult) -> np.ndarray:
    """Draw plate boxes, text, and confidence on a copy of the image."""

    annotated = image.copy()
    for plate in result.plates:
        x1, y1, x2, y2 = plate.bbox
        color = (45, 200, 80)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{plate.text or 'UNREAD'} det={plate.detection_confidence:.2f} ocr={plate.ocr_confidence:.2f}"
        text_y = max(20, y1 - 8)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated
