from __future__ import annotations

from app.config import Settings
from app.detector import UltralyticsPlateDetector, UltralyticsVehicleDetector
from app.pipeline import ANPRPipeline, PlateRecognizer
from app.recognizer import CRNNPlateRecognizer


def create_recognizer(settings: Settings) -> PlateRecognizer:
    """Load only OCR when evaluating labelled plate crops."""
    if settings.ocr_backend == "cct-onnx":
        from app.public_ocr import CCTOnnxPlateRecognizer

        return CCTOnnxPlateRecognizer(settings.ocr_weights, settings.ocr_config)
    else:
        return CRNNPlateRecognizer(settings.ocr_weights, device=settings.device)


def create_pipeline(settings: Settings | None = None) -> ANPRPipeline:
    settings = settings or Settings.from_env()
    detector = UltralyticsPlateDetector(
        settings.detector_weights,
        confidence_threshold=settings.detection_confidence,
        image_size=settings.detector_image_size,
        device=settings.device,
    )
    return ANPRPipeline(
        detector=detector,
        recognizer=create_recognizer(settings),
        crop_padding_ratio=settings.crop_padding_ratio,
        vehicle_detector=UltralyticsVehicleDetector(
            settings.vehicle_weights, confidence_threshold=settings.vehicle_confidence, device=settings.device,
        ) if settings.vehicle_weights and settings.vehicle_weights.is_file() else None,
    )
