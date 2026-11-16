from __future__ import annotations

from app.config import Settings
from app.detector import UltralyticsPlateDetector
from app.pipeline import ANPRPipeline
from app.recognizer import CRNNPlateRecognizer


def create_pipeline(settings: Settings | None = None) -> ANPRPipeline:
    settings = settings or Settings.from_env()
    detector = UltralyticsPlateDetector(
        settings.detector_weights,
        confidence_threshold=settings.detection_confidence,
        image_size=settings.detector_image_size,
        device=settings.device,
    )
    recognizer = CRNNPlateRecognizer(
        settings.ocr_weights,
        device=settings.device,
    )
    return ANPRPipeline(
        detector=detector,
        recognizer=recognizer,
        crop_padding_ratio=settings.crop_padding_ratio,
    )
