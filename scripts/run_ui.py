"""Start the web interface (start the API first: python scripts\\run_api.py).

Usage:  python scripts\\run_ui.py              # opens http://localhost:8501
        python scripts\\run_ui.py --port 8502
Stop with Ctrl+C.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from eip.config import PROJECT_ROOT, get_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument(
        "--address",
        default="127.0.0.1",
        help="0.0.0.0 inside Docker; keep 127.0.0.1 on your computer",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "app" / "streamlit_app.py"),
        "--server.port",
        str(args.port),
        "--server.address",
        args.address,
        "--server.headless",
        str(args.no_browser).lower(),
        "--browser.gatherUsageStats",
        "false",  # no telemetry
        # Same upload limit as the API, so the page never accepts a file the API rejects.
        "--server.maxUploadSize",
        str(get_config().api.max_upload_mb),
    ]
    try:
        return subprocess.call(command, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
