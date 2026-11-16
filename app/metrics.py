from __future__ import annotations

from app.text import normalize_plate_text


def levenshtein_distance(left: str, right: str) -> int:
    """Return the minimum single-character edits between two strings."""

    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            insertion = current[right_index - 1] + 1
            deletion = previous[right_index] + 1
            substitution = previous[right_index - 1] + (left_character != right_character)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def recognition_metrics(predictions: list[str], targets: list[str]) -> dict[str, float | int]:
    """Calculate exact plate accuracy and edit-distance character accuracy."""

    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    if not targets:
        return {
            "samples": 0,
            "exact_match_accuracy": 0.0,
            "character_accuracy": 0.0,
        }

    normalized_pairs = [
        (normalize_plate_text(prediction), normalize_plate_text(target))
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    exact_matches = sum(prediction == target for prediction, target in normalized_pairs)
    total_characters = sum(len(target) for _, target in normalized_pairs)
    total_edits = sum(levenshtein_distance(prediction, target) for prediction, target in normalized_pairs)
    character_accuracy = 1.0 - (total_edits / total_characters) if total_characters else 0.0
    return {
        "samples": len(targets),
        "exact_match_accuracy": exact_matches / len(targets),
        "character_accuracy": max(0.0, character_accuracy),
    }
