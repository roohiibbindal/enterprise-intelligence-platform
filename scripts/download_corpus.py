"""Download the starter corpus (5 public CFPB examination-procedure PDFs, about 5 MB).

Usage:  python scripts\\download_corpus.py   [--force]
Files go to data\\documents\\starter\\ and are checked against SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.retrieval.corpus import download_starter_corpus

logger = logging.getLogger("download_corpus")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    setup_logging("download_corpus")
    try:
        paths = download_starter_corpus(get_config(), force=args.force)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("%d starter documents ready in %s", len(paths), paths[0].parent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
