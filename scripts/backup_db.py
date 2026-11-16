"""Take a consistent SQLite backup without overwriting an existing file."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def backup(database: Path, output: Path) -> None:
    """Use SQLite's online Backup API and publish the result only after integrity checks."""
    if not database.is_file():
        raise ValueError("Source database does not exist")
    if output.exists():
        raise ValueError("Backup destination already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        source_uri = database.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(source_uri, uri=True) as source, sqlite3.connect(temporary) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup failed integrity check")
        # Atomic no-overwrite publication, including if another backup won a race.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Settings.from_env().parking_database_path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backup(args.database, args.output)
    print(f"Verified backup: {args.output}")


if __name__ == "__main__":
    main()
