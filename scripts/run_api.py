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

    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("PARKING_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PARKING_PORT", "8000")))
    parser.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default="info")
    args = parser.parse_args()
    os.chdir(ROOT)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level=args.log_level, workers=1)


if __name__ == "__main__":
    main()
