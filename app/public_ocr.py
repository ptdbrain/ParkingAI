"""Opt-in CCT ONNX adapter for publicly released fast-plate-ocr checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain import OCRResult
from app.text import normalize_plate_text


class CCTOnnxPlateRecognizer:
    """Read a plate with the upstream RGB/uint8 CCT v2 model and its declared alphabet."""

    backend_name = "cct-onnx-public"

    def __init__(self, weights_path: Path, config_path: Path, *, session: Any | None = None) -> None:
        import yaml

        if config_path.stat().st_size > 100_000:
            raise ValueError("OCR configuration is too large")
        config = yaml.safe_load(config_path.read_text())
        self.alphabet = str(config["alphabet"])
        self.pad_char = str(config["pad_char"])
        self.slots = int(config["max_plate_slots"])
        self.height, self.width = int(config["img_height"]), int(config["img_width"])
        if (
            not 1 <= self.slots <= 32
            or not 1 <= self.height <= 1024
            or not 1 <= self.width <= 1024
            or len(set(self.alphabet)) != len(self.alphabet)
            or self.pad_char not in self.alphabet
        ):
            raise ValueError("Invalid CCT model configuration")
        if (
            config["image_color_mode"] != "rgb"
            or config.get("keep_aspect_ratio", False)
            or config.get("interpolation", "linear") != "linear"
        ):
            raise ValueError("This adapter requires the upstream RGB, linear-resize CCT v2 configuration")
        if session is None:
            import onnxruntime as ort

            if not weights_path.is_file():
                raise FileNotFoundError(f"OCR weights not found: {weights_path}")
            ort.disable_telemetry_events()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            session = ort.InferenceSession(str(weights_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = session.get_inputs()[0].name
        outputs = [output.name for output in session.get_outputs()]
        self.output_name = "plate" if "plate" in outputs else outputs[0]

    def recognize(self, crop: np.ndarray) -> OCRResult:
        """Decode independent character slots; repeated letters are retained, unlike CTC decoding."""
        if crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
            raise ValueError("CCT OCR expects a non-empty uint8 BGR image")
        resized = cv2.resize(crop, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        output = np.asarray(self.session.run([self.output_name], {self.input_name: rgb[None]})[0])
        if output.size != self.slots * len(self.alphabet) or not np.isfinite(output).all():
            raise ValueError("OCR returned invalid character probabilities")
        probabilities = output.reshape(self.slots, len(self.alphabet))
        if (
            np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.allclose(
                probabilities.sum(axis=1),
                1,
                atol=0.01,
            )
        ):
            raise ValueError("CCT model must output normalized probabilities")
        indices = probabilities.argmax(axis=1)
        text = "".join(self.alphabet[index] for index in indices).rstrip(self.pad_char)
        confidence = float(probabilities.max(axis=1)[: len(text)].mean()) if text else 0.0
        return OCRResult(normalize_plate_text(text), round(confidence, 6))
