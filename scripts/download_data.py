"""Download the CFPB narrative archive exports listed in configs/config.yaml.

Usage (from the repository root, virtual environment active):

    python scripts\\download_data.py            # skip files already downloaded
    python scripts\\download_data.py --force    # download everything again
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config
from eip.data.download import download_archives
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging

logger = logging.getLogger("download_data")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    setup_logging("download_data")
    cfg = get_config()
    try:
        paths = download_archives(cfg, force=args.force)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    total_mb = sum(p.stat().st_size for p in paths) / 1024**2
    logger.info("%d files ready in %s (%.0f MB)", len(paths), cfg.paths.raw_dir, total_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
