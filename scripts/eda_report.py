"""Generate EDA charts and tables into reports/eda/ (run after build_dataset.py).

Usage (from the repository root, virtual environment active):

    python scripts\\eda_report.py
"""

from __future__ import annotations

import logging
import sys

from eip.config import get_config
from eip.data.eda import run_eda
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging

logger = logging.getLogger("eda_report")


def main() -> int:
    setup_logging("eda_report")
    try:
        summary = run_eda(get_config())
    except (EIPError, FileNotFoundError) as exc:
        logger.error("%s (run scripts\\build_dataset.py first)", exc)
        return 1
    logger.info("Open %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
