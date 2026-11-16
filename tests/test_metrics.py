from __future__ import annotations

from app.metrics import levenshtein_distance, recognition_metrics


def test_levenshtein_distance_counts_substitution_insertion_and_deletion() -> None:
    assert levenshtein_distance("51A12345", "51A12345") == 0
    assert levenshtein_distance("51A12345", "51A1234S") == 1
    assert levenshtein_distance("51A12345", "51A1234") == 1


def test_recognition_metrics_report_exact_and_character_accuracy() -> None:
    metrics = recognition_metrics(
        predictions=["51A12345", "30F99999"],
        targets=["51A12345", "30F99998"],
    )

    assert metrics["samples"] == 2
    assert metrics["exact_match_accuracy"] == 0.5
    assert metrics["character_accuracy"] == 15 / 16
