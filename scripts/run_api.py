from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    """Launch a single API process; camera ownership is local to this process."""
    import uvicorn
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default="info")
    args = parser.parse_args()
    load_dotenv(args.env_file.resolve(), override=False)
    host = args.host or os.getenv("PARKING_HOST", "127.0.0.1")
    port = args.port if args.port is not None else int(os.getenv("PARKING_PORT", "8000"))
    os.chdir(ROOT)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("app.main:app", host=host, port=port, log_level=args.log_level, workers=1)


if __name__ == "__main__":
    main()
