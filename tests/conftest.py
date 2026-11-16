"""Keep test application imports isolated from the operator's database and .env."""

import os
import tempfile
from pathlib import Path


def pytest_configure(config):
    config.parking_temp = tempfile.TemporaryDirectory(prefix="parking-tests-")
    environment = {
        "PARKING_DATABASE_PATH": str(Path(config.parking_temp.name) / "default.sqlite3"),
        "PARKING_API_KEY": "",
        "PARKING_ENABLE_DEMO": "true",
        "VEHICLE_ENRICHMENT_ENABLED": "false",
    }
    config.parking_old_environment = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)


def pytest_unconfigure(config):
    for key, value in config.parking_old_environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    config.parking_temp.cleanup()
