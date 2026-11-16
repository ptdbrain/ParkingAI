from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.main import decode_image


def test_decode_image_reads_encoded_image_bytes() -> None:
    image = np.full((20, 30, 3), 127, dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded

    decoded = decode_image(buffer.tobytes())

    assert decoded.shape == (20, 30, 3)


def test_decode_image_rejects_invalid_payload() -> None:
    with pytest.raises(ValueError, match="valid image"):
        decode_image(b"not-an-image")
