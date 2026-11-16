from __future__ import annotations

import numpy as np

from app.recognizer import preprocess_plate_crop


def test_preprocess_plate_crop_resizes_and_normalizes_grayscale() -> None:
    crop = np.full((20, 80, 3), 255, dtype=np.uint8)

    tensor = preprocess_plate_crop(crop, image_height=32, image_width=160)

    assert tensor.shape == (1, 32, 160)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0


def test_preprocess_plate_crop_rejects_empty_image() -> None:
    crop = np.zeros((0, 0, 3), dtype=np.uint8)

    try:
        preprocess_plate_crop(crop, image_height=32, image_width=160)
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("Expected preprocess_plate_crop to reject an empty image")
