from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    detector_weights: Path = Path("models/detector/best.pt")
    ocr_weights: Path = Path("models/ocr/crnn_best.pt")
    detection_confidence: float = 0.25
    detector_image_size: int = 640
    crop_padding_ratio: float = 0.05
    device: str = "auto"
    parking_database_path: Path = Path("parking.sqlite3")
    ocr_confidence: float = 0.7
    ocr_backend: str = "crnn"
    ocr_config: Path | None = None
    api_key: str = ""
    enable_demo: bool = True
    max_request_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    camera_media_root: Path = Path("videos")
    camera_interval: float = 0.5
    camera_confirmations: int = 3
    camera_empty_confirmations: int = 5
    camera_max_count: int = 8
    tracking_reid_enabled: bool = True
    tracking_max_age: float = 3.0
    tracking_trail_points: int = 64
    tracking_min_hits: int = 2
    vehicle_weights: Path | None = Path("models/public/yolo11n.pt")
    vehicle_confidence: float = 0.35
    enrichment_enabled: bool = True
    reid_weights: Path = Path("models/reid/vehicle-reid-0001.onnx")
    reid_similarity: float = 0.8
    vlm_url: str = "http://127.0.0.1:11434"
    vlm_model: str = "qwen3-vl:4b-instruct"
    vlm_timeout: float = 30.0
    vlm_max_image_size: int = 512
    enrichment_cooldown: float = 300.0
    ocr_review_root: Path = Path("datasets/ocr_review")

    def __post_init__(self) -> None:
        if self.ocr_backend not in {"crnn", "cct-onnx"}:
            raise ValueError("ocr_backend must be crnn or cct-onnx")
        if self.ocr_backend == "cct-onnx" and self.ocr_config is None:
            raise ValueError("ANPR_OCR_CONFIG is required for cct-onnx")
        for name in ("detection_confidence", "ocr_confidence", "reid_similarity", "vehicle_confidence"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not math.isfinite(self.crop_padding_ratio) or not 0 <= self.crop_padding_ratio <= 1:
            raise ValueError("crop_padding_ratio must be between 0 and 1")
        if not math.isfinite(self.camera_interval) or self.camera_interval <= 0:
            raise ValueError("camera_interval must be positive")
        if not math.isfinite(self.tracking_max_age) or not 0 < self.tracking_max_age <= 60:
            raise ValueError("tracking_max_age must be between 0 and 60 seconds")
        for name in ("tracking_trail_points", "tracking_min_hits"):
            if not isinstance(getattr(self, name), int) or not 1 <= getattr(self, name) <= 512:
                raise ValueError(f"{name} must be an integer between 1 and 512")
        if not math.isfinite(self.vlm_timeout) or not 0 < self.vlm_timeout <= 120:
            raise ValueError("vlm_timeout must be between 0 and 120 seconds")
        if not 128 <= self.vlm_max_image_size <= 768:
            raise ValueError("vlm_max_image_size must be between 128 and 768")
        if not math.isfinite(self.enrichment_cooldown) or self.enrichment_cooldown < 0:
            raise ValueError("enrichment_cooldown must be non-negative")
        for name in (
            "detector_image_size",
            "max_request_bytes",
            "max_image_pixels",
            "camera_confirmations",
            "camera_empty_confirmations",
            "camera_max_count",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_env(cls) -> Settings:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
        return cls(
            detector_weights=Path(os.getenv("ANPR_DETECTOR_WEIGHTS", "models/detector/best.pt")),
            ocr_weights=Path(os.getenv("ANPR_OCR_WEIGHTS", "models/ocr/crnn_best.pt")),
            detection_confidence=float(os.getenv("ANPR_DETECTION_CONFIDENCE", "0.25")),
            detector_image_size=int(os.getenv("ANPR_DETECTOR_IMAGE_SIZE", "640")),
            crop_padding_ratio=float(os.getenv("ANPR_CROP_PADDING_RATIO", "0.05")),
            device=os.getenv("ANPR_DEVICE", "auto"),
            parking_database_path=Path(os.getenv("PARKING_DATABASE_PATH", "parking.sqlite3")),
            ocr_confidence=float(os.getenv("ANPR_OCR_CONFIDENCE", "0.7")),
            ocr_backend=os.getenv("ANPR_OCR_BACKEND", "crnn"),
            ocr_config=Path(os.environ["ANPR_OCR_CONFIG"]) if os.getenv("ANPR_OCR_CONFIG") else None,
            api_key=os.getenv("PARKING_API_KEY", ""),
            enable_demo=os.getenv("PARKING_ENABLE_DEMO", "true").lower() in {"1", "true", "yes"},
            max_request_bytes=int(os.getenv("PARKING_MAX_REQUEST_BYTES", str(10 * 1024 * 1024))),
            max_image_pixels=int(os.getenv("ANPR_MAX_IMAGE_PIXELS", "20000000")),
            camera_media_root=Path(os.getenv("CAMERA_MEDIA_ROOT", "videos")),
            camera_interval=float(os.getenv("CAMERA_INTERVAL", "0.5")),
            camera_confirmations=int(os.getenv("CAMERA_CONFIRMATIONS", "3")),
            camera_empty_confirmations=int(os.getenv("CAMERA_EMPTY_CONFIRMATIONS", "5")),
            camera_max_count=int(os.getenv("CAMERA_MAX_COUNT", "8")),
            tracking_reid_enabled=os.getenv("TRACKING_REID_ENABLED", "true").lower() in {"1", "true", "yes"},
            tracking_max_age=float(os.getenv("TRACKING_MAX_AGE", "3")),
            tracking_trail_points=int(os.getenv("TRACKING_TRAIL_POINTS", "64")),
            tracking_min_hits=int(os.getenv("TRACKING_MIN_HITS", "2")),
            vehicle_weights=Path(os.environ.get("VEHICLE_DETECTOR_WEIGHTS", "models/public/yolo11n.pt"))
            if os.getenv("VEHICLE_DETECTOR_WEIGHTS", "models/public/yolo11n.pt")
            else None,
            vehicle_confidence=float(os.getenv("VEHICLE_DETECTION_CONFIDENCE", "0.35")),
            enrichment_enabled=os.getenv("VEHICLE_ENRICHMENT_ENABLED", "true").lower() in {"1", "true", "yes"},
            reid_weights=Path(os.getenv("REID_WEIGHTS", "models/reid/vehicle-reid-0001.onnx")),
            reid_similarity=float(os.getenv("REID_SIMILARITY", "0.8")),
            vlm_url=os.getenv("VLM_URL", "http://127.0.0.1:11434"),
            vlm_model=os.getenv("VLM_MODEL", "qwen3-vl:4b-instruct"),
            vlm_timeout=float(os.getenv("VLM_TIMEOUT", "30")),
            vlm_max_image_size=int(os.getenv("VLM_MAX_IMAGE_SIZE", "512")),
            enrichment_cooldown=float(os.getenv("VEHICLE_ENRICHMENT_COOLDOWN", "300")),
            ocr_review_root=Path(os.getenv("OCR_REVIEW_ROOT", "datasets/ocr_review")),
        )
