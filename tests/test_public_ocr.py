from types import SimpleNamespace

import numpy as np
import pytest

from app.public_ocr import CCTOnnxPlateRecognizer
from scripts.fetch_public_assets import fetch_asset
from scripts.test_public_system import intersection_over_union, load_annotations


class Session:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="plate"), SimpleNamespace(name="region")]

    def run(self, names, inputs):
        self.received = inputs["input"]
        return [self.probabilities]


def recognizer(tmp_path, probabilities):
    config = tmp_path / "model.yaml"
    config.write_text(
        "alphabet: ABC_\npad_char: _\nmax_plate_slots: 4\nimg_height: 8\nimg_width: 16\nimage_color_mode: rgb\n"
    )
    session = Session(probabilities)
    return CCTOnnxPlateRecognizer(tmp_path / "unused.onnx", config, session=session), session


def test_cct_preserves_repeated_characters_and_uses_rgb_uint8(tmp_path):
    probabilities = np.full((1, 4, 4), 0.01, np.float32)
    for slot, char in enumerate([0, 0, 1, 3]):
        probabilities[0, slot, char] = 0.97
    model, session = recognizer(tmp_path, probabilities)
    result = model.recognize(np.full((10, 20, 3), (10, 20, 30), np.uint8))
    assert result.text == "AAB"
    assert result.confidence == pytest.approx(0.97)
    assert session.received.dtype == np.uint8
    assert session.received.shape == (1, 8, 16, 3)
    assert session.received[0, 0, 0].tolist() == [30, 20, 10]


def test_cct_rejects_malformed_probability_output(tmp_path):
    model, _ = recognizer(tmp_path, np.zeros((1, 4, 4), np.float32))
    with pytest.raises(ValueError, match="normalized probabilities"):
        model.recognize(np.zeros((10, 20, 3), np.uint8))
    with pytest.raises(ValueError, match="non-empty"):
        model.recognize(np.zeros((0, 20, 3), np.uint8))


def test_upstream_annotations_and_matching_do_not_depend_on_predicted_text(tmp_path):
    path = tmp_path / "frame.txt"
    path.write_text("frame.jpg\t10\t20\t30\t10\tABC1234\n")
    assert load_annotations(path) == [{"bbox": [10, 20, 40, 30], "text": "ABC1234"}]
    assert intersection_over_union([10, 20, 40, 30], [10, 20, 40, 30]) == 1
    assert intersection_over_union([0, 0, 1, 1], [2, 2, 3, 3]) == 0
    path.write_text("bad annotation")
    with pytest.raises(ValueError, match="format"):
        load_annotations(path)


def test_downloader_rejects_path_escape_and_unencrypted_sources(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        fetch_asset({"path": "../escaped.onnx", "url": "https://example.org/model.onnx"}, tmp_path)
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_asset({"path": "model.onnx", "url": "http://example.org/model.onnx"}, tmp_path)


def test_cached_model_is_checked_against_expected_digest(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"corrupted-model")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_asset(
            {"key": "model", "path": "model.onnx", "url": "https://example.org/model.onnx", "sha256": "0" * 64},
            tmp_path,
        )
