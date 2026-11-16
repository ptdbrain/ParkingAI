"""Download the official Open Model Zoo vehicle Re-ID ONNX model with checksum verification."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.error import URLError

URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/"
    "vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx"
)
SHA384 = "0515ce72f653c39780d5b87dfed7255d396dd2b1e8b6e91fbaacdfad1da189166343157273c02f3b0fede3050ef7abb7"
ORIGINAL_URL = "https://drive.google.com/uc?export=download&id=1MEtaIr_9mWuntGD9edydFl_T5waloNRm"


def download(output: Path) -> None:
    """Install only a verified model; leave an existing valid file untouched."""
    if output.is_file() and hashlib.sha384(output.read_bytes()).hexdigest() == SHA384:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as target:
            temporary = Path(target.name)
            digest = hashlib.sha384()
            size = 0
            try:
                response = urllib.request.urlopen(URL, timeout=20)
            except (URLError, TimeoutError):
                response = urllib.request.urlopen(ORIGINAL_URL, timeout=30)
            with response:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 10_000_000:
                        raise ValueError("Unexpected model size")
                    target.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != SHA384:
            raise ValueError("Re-ID model checksum mismatch")
        temporary.chmod(0o644)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/reid/vehicle-reid-0001.onnx"))
    args = parser.parse_args()
    download(args.output)
    print(f"Verified Re-ID model: {args.output}")


if __name__ == "__main__":
    main()
