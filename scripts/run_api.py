"""Start the API on this computer.

Usage:  python scripts\\run_api.py            # http://127.0.0.1:8000, docs at /docs
        python scripts\\run_api.py --port 8001
Stop with Ctrl+C. Host, port and the optional API key come from .env.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import uvicorn

from eip.config import get_settings
from eip.logging_setup import setup_logging

logger = logging.getLogger("run_api")


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=settings.api_host)
    parser.add_argument("--port", type=int, default=settings.api_port)
    args = parser.parse_args()

    setup_logging("api")
    in_container = os.environ.get("EIP_CONTAINER") == "1"
    if (
        args.host not in ("127.0.0.1", "localhost")
        and not in_container
        and not settings.api_key.get_secret_value()
    ):
        logger.warning(
            "Listening on %s without API_KEY: anyone on the network can call it.", args.host
        )
    from eip.api.app import app  # import after logging is configured

    logger.info("Docs: http://%s:%s/docs", args.host, args.port)
    # One worker: the models live in this process's memory (a second worker would load
    # them again, which an 8 GB laptop cannot afford). log_config=None keeps our logging.
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_config=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
