"""Create, verify or restore a local SQLite + OCR image backup without overwriting existing data."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from dotenv import load_dotenv

    from app.config import Settings
    from app.workspace_backup import DEFAULT_MAX_BYTES, create_backup, restore_backup, verify_backup

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Snapshot the database and all referenced OCR images")
    create.add_argument("--env-file", type=Path, default=ROOT / ".env")
    create.add_argument("--database", type=Path)
    create.add_argument("--media-root", type=Path)
    create.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Verify checksums without restoring")
    verify.add_argument("--archive", type=Path, required=True)
    restore = commands.add_parser("restore", help="Restore into a new directory; existing data is never replaced")
    restore.add_argument("--archive", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    for command in (create, verify, restore):
        command.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()
    try:
        if args.command == "create":
            load_dotenv(args.env_file, override=False)
            settings = Settings.from_env()
            result = create_backup(
                args.database or settings.parking_database_path,
                args.media_root or settings.ocr_review_root,
                args.output,
                max_bytes=args.max_bytes,
            )
        elif args.command == "verify":
            result = verify_backup(args.archive, max_bytes=args.max_bytes)
        else:
            result = restore_backup(args.archive, args.output, max_bytes=args.max_bytes)
    except (OSError, ValueError, sqlite3.DatabaseError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
