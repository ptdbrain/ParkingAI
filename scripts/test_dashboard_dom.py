"""Run dashboard DOM integration tests against a disposable local database."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="parking-dom-") as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        environment = {
            **os.environ,
            "PARKING_DATABASE_PATH": str(Path(directory) / "parking.sqlite3"),
            "PARKING_TEST_URL": f"http://127.0.0.1:{port}",
            "PARKING_API_KEY": "dashboard-dom-key",
            "PARKING_TEST_API_KEY": "dashboard-dom-key",
            "PARKING_ENABLE_DEMO": "true",
            "VEHICLE_ENRICHMENT_ENABLED": "false",
            "NODE_PATH": str(ROOT / "frontend" / "node_modules"),
        }
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Test API failed to start")
                try:
                    with urllib.request.urlopen(environment["PARKING_TEST_URL"] + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Test API did not become ready")
            subprocess.run(["node", "tests/dashboard_dom.cjs"], cwd=ROOT, env=environment, check=True, timeout=30)
        finally:
            server.terminate()
            server.wait(timeout=5)


if __name__ == "__main__":
    main()
