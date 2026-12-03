"""Build the processed train / validation / test / prod_stream splits.

Usage (from the repository root, virtual environment active):

    python scripts\\build_dataset.py                 # reuse interim files if present
    python scripts\\build_dataset.py --force-ingest  # re-read the raw ZIPs too

Writes data/processed/*.parquet and reports/data/data_report.{json,md}.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from eip.config import get_config
from eip.data.pipeline import build_dataset
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging

logger = logging.getLogger("build_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force-ingest", action="store_true", help="re-read raw ZIPs into data/interim"
    )
    args = parser.parse_args()

    setup_logging("build_dataset")
    cfg = get_config()
    start = time.perf_counter()
    try:
        report = build_dataset(cfg, force_ingest=args.force_ingest)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1

    for name, s in report["splits"].items():
        rate = f"{s['relief_rate']:.1%}" if s["relief_rate"] is not None else "n/a"
        logger.info(
            "%-11s %7d rows  %s..%s  relief rate %s",
            name,
            s["rows"],
            s["date_min"],
            s["date_max"],
            rate,
        )
    logger.info("Leakage check passed. Report: %s", cfg.paths.reports_dir / "data")
    logger.info("Done in %.0f s", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
