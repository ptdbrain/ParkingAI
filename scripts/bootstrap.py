"""Create a Python 3.12 environment without overwriting an existing broken .venv."""

from __future__ import annotations

import argparse
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-parking")
    parser.add_argument("--inference", action="store_true", help="Install Torch, TorchVision and Ultralytics")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="PyTorch build (default: cpu)")
    parser.add_argument("--dev", action="store_true", help="Install pytest, Ruff and HTTP API test dependencies")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12: python3.12 scripts/bootstrap.py --inference --dev")
    environment = args.venv.resolve()
    executable = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if executable.exists():
        version = subprocess.check_output([str(executable), "-c", "import sys;print(sys.version_info[:2])"], text=True)
        if version.strip() != "(3, 12)":
            parser.error("Existing environment has another Python version; choose a new --venv path")
    else:
        venv.create(environment, with_pip=True)
    requirement = "requirements-dev.txt" if args.dev else "requirements.txt"
    subprocess.run([str(executable), "-m", "pip", "install", "-r", requirement], cwd=ROOT, check=True)
    if args.inference:
        if args.device == "cpu":
            subprocess.run(
                [
                    str(executable),
                    "-m",
                    "pip",
                    "install",
                    "torch",
                    "torchvision",
                    "--index-url",
                    "https://download.pytorch.org/whl/cpu",
                ],
                cwd=ROOT,
                check=True,
            )
        subprocess.run(
            [str(executable), "-m", "pip", "install", "-r", "requirements-inference.txt"], cwd=ROOT, check=True
        )
    print(f"Environment ready: {executable}")
    print(f"Run: {executable} scripts/run_api.py")


if __name__ == "__main__":
    main()
