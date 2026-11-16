from __future__ import annotations

from app.text import decode_ctc, normalize_plate_text


def test_normalize_plate_text_keeps_only_uppercase_alphanumeric() -> None:
    assert normalize_plate_text(" 51a-123.45 ") == "51A12345"


def test_decode_ctc_removes_blanks_and_repeated_tokens() -> None:
    characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    indices = [0, 6, 6, 2, 0, 11, 11, 2, 3, 4, 5, 6]
    probabilities = [0.9, 0.8, 0.7, 0.95, 0.9, 0.85, 0.8, 0.9, 0.88, 0.87, 0.86, 0.84]

    result = decode_ctc(indices, probabilities, characters)

    assert result.text == "51A12345"
    assert 0.84 <= result.confidence <= 0.90
