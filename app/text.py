from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True, slots=True)
class DecodedText:
    text: str
    confidence: float


def normalize_plate_text(text: str) -> str:
    """Normalize OCR output to the model alphabet."""

    return "".join(character for character in text.upper() if character.isalnum())


def decode_ctc(
    indices: list[int],
    probabilities: list[float],
    characters: str,
    *,
    blank_index: int = 0,
) -> DecodedText:
    """Greedily decode one CTC sequence."""

    if len(indices) != len(probabilities):
        raise ValueError("indices and probabilities must have the same length")

    decoded: list[str] = []
    selected_probabilities: list[float] = []
    previous_index: int | None = None
    for index, probability in zip(indices, probabilities, strict=True):
        if index != blank_index and index != previous_index:
            character_position = index - 1 if index > blank_index else index
            if 0 <= character_position < len(characters):
                decoded.append(characters[character_position])
                selected_probabilities.append(float(probability))
        previous_index = index

    confidence = fmean(selected_probabilities) if selected_probabilities else 0.0
    return DecodedText(text="".join(decoded), confidence=round(confidence, 6))
