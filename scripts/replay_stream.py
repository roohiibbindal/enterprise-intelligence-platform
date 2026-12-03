"""Send July complaints through the running API, oldest first, as live traffic.

Usage:  python scripts\\replay_stream.py               # first 500 July complaints
        python scripts\\replay_stream.py --limit 2000
Start the API first (python scripts\\run_api.py). Each complaint is scored (/v1/risk) and
routed (/v1/route); the API logs both to logs\\predictions.jsonl, which
scripts\\monitor.py then summarizes. No LLM calls are made.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from eip.config import get_config, get_settings
from eip.data.pipeline import load_split
from eip.logging_setup import setup_logging
from eip.ui.client import APIClient, APIError

logger = logging.getLogger("replay_stream")

FIELDS = ("product", "sub_product", "issue", "sub_issue", "company", "state")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    setup_logging("replay_stream")
    cfg, settings = get_config(), get_settings()
    api = APIClient(settings.api_url, settings.api_key.get_secret_value())
    try:
        api.health()
    except APIError as exc:
        logger.error("%s", exc)
        return 1

    stream = load_split(cfg, "prod_stream").sort_values(["date_received", "complaint_id"])
    stream = stream.head(args.limit)
    limit = cfg.api.max_narrative_chars
    start, sent = time.perf_counter(), 0
    for i, row in enumerate(stream.itertuples(index=False), 1):
        record = {f: (None if str(getattr(row, f)) == "<NA>" else getattr(row, f)) for f in FIELDS}
        record |= {
            "narrative": str(row.narrative)[:limit],
            "tag_older_american": bool(row.tag_older_american),
            "tag_servicemember": bool(row.tag_servicemember),
        }
        try:
            api.risk(record, explain=False)
            api.route(record["narrative"])
            sent += 1
        except APIError as exc:
            logger.warning("complaint %s skipped: %s", row.complaint_id, exc)
        if i % 100 == 0:
            logger.info(
                "%d / %d sent (%.0f per second)", i, len(stream), i / (time.perf_counter() - start)
            )
    logger.info(
        "Done: %d complaints in %.0f s. Now run: python scripts\\monitor.py",
        sent,
        time.perf_counter() - start,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
