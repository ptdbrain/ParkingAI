from __future__ import annotations

from training.train_ocr import is_better_metrics


def test_ocr_checkpoint_selection_prioritizes_exact_plate_accuracy() -> None:
    best = {
        "exact_match_accuracy": 0.70,
        "character_accuracy": 0.95,
        "valid_loss": 0.3,
    }

    assert is_better_metrics(
        {
            "exact_match_accuracy": 0.71,
            "character_accuracy": 0.90,
            "valid_loss": 0.5,
        },
        best,
    )
    assert not is_better_metrics(
        {
            "exact_match_accuracy": 0.69,
            "character_accuracy": 0.99,
            "valid_loss": 0.1,
        },
        best,
    )


def test_ocr_checkpoint_selection_uses_character_accuracy_as_tie_breaker() -> None:
    best = {
        "exact_match_accuracy": 0.70,
        "character_accuracy": 0.90,
        "valid_loss": 0.3,
    }

    assert is_better_metrics(
        {
            "exact_match_accuracy": 0.70,
            "character_accuracy": 0.91,
            "valid_loss": 0.5,
        },
        best,
    )
