"""Registry downloads must remain verifiable even when using the IPv4 fallback."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts import setup_test_ollama


def test_ipv4_pull_installs_only_verified_blobs_and_checks_cached_content(tmp_path, monkeypatch):
    contents = [b"configuration", b"public-model-fixture"]
    by_digest = {"sha256:" + hashlib.sha256(data).hexdigest(): data for data in contents}
    descriptors = [{"digest": digest, "size": len(data)} for digest, data in by_digest.items()]
    manifest = json.dumps({"config": descriptors[0], "layers": descriptors[1:]}).encode()
    monkeypatch.setattr(setup_test_ollama, "ROOT", tmp_path)
    monkeypatch.setattr(setup_test_ollama.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(manifest))

    def download(arguments, *, check):
        assert "--ipv4" in arguments and check
        digest = arguments[-1].rsplit("/", 1)[-1]
        Path(arguments[arguments.index("--output") + 1]).write_bytes(by_digest[digest])

    monkeypatch.setattr(setup_test_ollama.subprocess, "run", download)
    setup_test_ollama.pull_ipv4()
    destination = tmp_path / "models/ollama/manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
    assert destination.read_bytes() == manifest
    for digest, data in by_digest.items():
        assert (tmp_path / "models/ollama/blobs" / digest.replace(":", "-")).read_bytes() == data

    cached = tmp_path / "models/ollama/blobs" / descriptors[1]["digest"].replace(":", "-")
    cached.write_bytes(b"x" * len(contents[1]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup_test_ollama.pull_ipv4()


@pytest.mark.parametrize(
    ("digest", "size", "error"),
    [("sha256:../../escape", 1, "Invalid registry"), ("sha256:" + "a" * 64, 7 * 1024**3, "limit")],
)
def test_ipv4_pull_rejects_unsafe_descriptors_before_downloading(tmp_path, monkeypatch, digest, size, error):
    manifest = json.dumps({"config": {"digest": digest, "size": size}, "layers": []}).encode()
    monkeypatch.setattr(setup_test_ollama, "ROOT", tmp_path)
    monkeypatch.setattr(setup_test_ollama.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(manifest))
    with pytest.raises(ValueError, match=error):
        setup_test_ollama.pull_ipv4()
    assert not (tmp_path / "models").exists()
