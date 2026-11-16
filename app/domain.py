from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class PlateDetection:
    bbox: list[int]
    confidence: float


@dataclass(frozen=True, slots=True)
class OCRResult:
    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class PlateRecognition:
    bbox: list[int]
    detection_confidence: float
    text: str
    ocr_confidence: float
    detector_backend: str
    ocr_backend: str


@dataclass(frozen=True, slots=True)
class ANPRResult:
    image_width: int
    image_height: int
    processing_ms: float
    plates: list[PlateRecognition]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
