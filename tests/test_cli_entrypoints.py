from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_build_ocr_crops_script_can_run_directly() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_ocr_crops.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_train_ocr_script_can_run_directly_without_importing_torch() -> None:
    result = subprocess.run(
        [sys.executable, "training/train_ocr.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
