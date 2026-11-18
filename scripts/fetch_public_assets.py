"""Download public testing assets with provenance and integrity verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]


def _open_download(request):
    for attempt in range(3):
        try:
            return urllib.request.urlopen(request, timeout=60)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def fetch_asset(asset: dict, root: Path = ROOT) -> dict:
    """Install a verified download atomically, confined to the selected project root."""
    root = root.resolve()
    target = (root / asset["path"]).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Asset path escapes the project root")
    if not asset["url"].startswith("https://"):
        raise ValueError("Public assets must use HTTPS")
    target.parent.mkdir(parents=True, exist_ok=True)

    def verify(path: Path) -> str:
        size = path.stat().st_size
        if asset.get("size") is not None and size != asset["size"]:
            raise ValueError(f"Unexpected size: {asset['key']}")
        digest = hashlib.sha256()
        blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                blob.update(chunk)
        checksum = digest.hexdigest()
        if asset.get("sha256") and checksum != asset["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {asset['key']}")
        if asset.get("git_blob_sha1") and blob.hexdigest() != asset["git_blob_sha1"]:
            raise ValueError(f"Git blob checksum mismatch: {asset['key']}")
        return checksum

    if target.exists() and (asset.get("sha256") or asset.get("git_blob_sha1")):
        checksum = verify(target)
    else:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                request = urllib.request.Request(asset["url"], headers={"User-Agent": "edge-parking-public-test/1.0"})
                with _open_download(request) as response:
                    size, last_progress = 0, time.monotonic()
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > asset.get("size", 100_000_000):
                            raise ValueError("Download exceeded the configured asset size limit")
                        output.write(chunk)
                        if time.monotonic() - last_progress > 30:
                            print(f"Downloading {asset['key']}: {size // 1024**2} MiB", flush=True)
                            last_progress = time.monotonic()
            checksum = verify(temporary)
            temporary.chmod(0o644)
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {**asset, "sha256": checksum, "bytes": target.stat().st_size, "verified_at": datetime.now(UTC).isoformat()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "docs/public_test_assets.json")
    parser.add_argument(
        "--ollama", action="store_true", help="Also download the official local Ollama runtime (1.5 GB)"
    )
    parser.add_argument("--only", nargs="*", help="Download only the listed asset keys")
    args = parser.parse_args()
    assets = json.loads(args.catalog.read_text())["assets"]
    selected = [
        a
        for a in assets
        if (a.get("profile") != "ollama" or args.ollama) and (args.only is None or a["key"] in args.only)
    ]
    if args.only and set(args.only) - {a["key"] for a in selected}:
        parser.error("Unknown key or Ollama asset selected without --ollama")
    results, failures = [], []
    manifest = ROOT / "runs/public_test/downloads.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = {executor.submit(fetch_asset, a): a for a in selected}
        for future in as_completed(pending):
            asset = pending[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"key": asset["key"], "error": str(exc)})
                print(f"Failed {asset['key']}: {type(exc).__name__}", flush=True)
            if len(results) % 10 == 0 or len(results) + len(failures) == len(selected):
                print(f"Verified {len(results)}/{len(selected)} assets", flush=True)
            manifest.write_text(json.dumps({"assets": results, "failures": failures}, indent=2) + "\n")
    print(f"Manifest: {manifest}")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
