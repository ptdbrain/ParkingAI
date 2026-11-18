"""Install the verified official Ollama archive privately, without sudo or Docker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3-vl:4b-instruct"
REGISTRY = "https://registry.ollama.ai/v2/library/qwen3-vl"


def pull_ipv4() -> None:
    """Fetch official registry blobs through curl's IPv4 transport, verifying every digest."""
    with urllib.request.urlopen(f"{REGISTRY}/manifests/4b-instruct", timeout=60) as response:
        manifest_bytes = response.read(100_001)
    if len(manifest_bytes) > 100_000:
        raise ValueError("Registry manifest is too large")
    manifest = json.loads(manifest_bytes)
    blobs = [manifest["config"], *manifest["layers"]]
    if sum(blob["size"] for blob in blobs) > 6 * 1024**3:
        raise ValueError("Model exceeds the six GiB test download limit")
    for blob in blobs:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", blob["digest"]) or blob["size"] <= 0:
            raise ValueError("Invalid registry blob descriptor")
    directory = ROOT / "models/ollama/blobs"
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(blob: dict) -> None:
        target = directory / blob["digest"].replace(":", "-")
        temporary = target.with_name(target.name + "-ipv4-download")
        candidate = target if target.exists() else temporary
        if not target.exists():
            print(f"Downloading {blob['digest'][:19]} ({blob['size'] / 1024**2:.1f} MiB)", flush=True)
            subprocess.run(
                [
                    "curl", "--ipv4", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "4", "--connect-timeout", "30", "--max-time", "3600",
                    "--max-filesize", str(blob["size"]),
                    "--continue-at", "-", "--output", str(temporary), f"{REGISTRY}/blobs/{blob['digest']}",
                ],
                check=True,
            )
        if candidate.stat().st_size != blob["size"]:
            raise ValueError(f"Unexpected blob size: {blob['digest']}")
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != blob["digest"].split(":", 1)[1]:
            raise ValueError(f"Blob checksum mismatch: {blob['digest']}")
        if candidate == temporary:
            os.replace(temporary, target)
        print(f"Verified {blob['digest'][:19]}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(fetch, blobs))
    destination = ROOT / "models/ollama/manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_bytes(manifest_bytes)
    os.replace(temporary, destination)
    print(f"Installed {MODEL}; manifest sha256:{hashlib.sha256(manifest_bytes).hexdigest()}", flush=True)


def install() -> Path:
    """Extract only a checksum-verified archive with Python's safe tar extraction filter."""
    catalog = json.loads((ROOT / "docs/public_test_assets.json").read_text())
    asset = next(a for a in catalog["assets"] if a["key"] == "ollama_linux")
    archive = ROOT / asset["path"]
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != asset["sha256"]:
        raise ValueError("Ollama archive checksum mismatch; run fetch_public_assets.py --ollama first")
    directory = ROOT / "artifacts/tools/ollama"
    marker = directory / "verified-install.json"
    executable = directory / "bin/ollama"
    if (
        marker.is_file()
        and executable.is_file()
        and json.loads(marker.read_text())["archive_sha256"] == asset["sha256"]
    ):
        return executable
    directory.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as decompressor:
        with tarfile.open(fileobj=decompressor.stdout, mode="r|") as bundle:
            bundle.extractall(directory, filter="data")
        if decompressor.wait() != 0:
            raise RuntimeError("Unable to decompress the Ollama archive")
    if not executable.is_file():
        raise ValueError("Official archive did not contain bin/ollama")
    marker.write_text(json.dumps({"archive_sha256": asset["sha256"], "source": asset["source"]}) + "\n")
    return executable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument(
        "--pull", action="store_true", help="Pull Qwen3-VL using an already running private test service"
    )
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--ipv4", action="store_true", help="Use curl IPv4 for registry downloads with --pull")
    args = parser.parse_args()
    if args.ipv4 and not args.pull:
        parser.error("--ipv4 requires --pull")
    executable = install()
    environment = {
        **os.environ,
        "OLLAMA_MODELS": str(ROOT / "models/ollama"),
        "OLLAMA_HOST": f"127.0.0.1:{args.port}",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_KEEP_ALIVE": "60s",
        "OLLAMA_CONTEXT_LENGTH": "4096",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "GOMAXPROCS": "4",
    }
    if args.serve:
        os.execve(executable, [str(executable), "serve"], environment)
    elif args.pull:
        if args.ipv4:
            pull_ipv4()
            return
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/api/pull",
            data=json.dumps({"model": MODEL, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        progress = {}
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                key = event.get("digest", event.get("status", "pull"))
                if event.get("total"):
                    percent = int(100 * event.get("completed", 0) / event["total"])
                    if percent // 10 > progress.get(key, -1):
                        print(f"{event['status']}: {percent}%", flush=True)
                        progress[key] = percent // 10
                elif event.get("status") != progress.get("status"):
                    print(event.get("status"), flush=True)
                    progress["status"] = event.get("status")
    else:
        print(f"Installed private Ollama: {executable}")
        print("Start: python scripts/setup_test_ollama.py --serve")
        print("Then: python scripts/setup_test_ollama.py --pull")


if __name__ == "__main__":
    main()
