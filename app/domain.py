from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class PlateDetection:
    bbox: list[int]
    confidence: float


@dataclass(frozen=True, slots=True)
class VehicleDetection:
    bbox: list[int]
    confidence: float
    kind: str


@dataclass(frozen=True, slots=True)
class PersonDetection:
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
    # None means occupancy was not evaluated; [] means it was evaluated and no vehicle was found.
    vehicles: list[VehicleDetection] | None = None

    people: list[PersonDetection] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
