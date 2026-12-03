"""Score one complaint with the champion model and show why (SHAP top features).

Usage (from the repository root, virtual environment active):

    python scripts\\predict_one.py --from-test 0      # row 0 of the test split
    python scripts\\predict_one.py --text "I was charged twice and want a refund" ^
        --product "Checking or savings account"
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config
from eip.data.pipeline import load_split
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.ml.explain import top_contributions
from eip.ml.predict import load_bundle, predict_one, prepare_records

logger = logging.getLogger("predict_one")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-test", type=int, metavar="ROW", help="row number in test split")
    group.add_argument("--text", help="complaint narrative to score")
    parser.add_argument("--product", default="Checking or savings account")
    parser.add_argument("--company")
    parser.add_argument("--issue")
    args = parser.parse_args()

    setup_logging("predict_one")
    try:
        bundle = load_bundle()
        actual = None
        if args.from_test is not None:
            row = load_split(get_config(), "test").iloc[args.from_test]
            record = {k: (None if str(v) == "<NA>" else v) for k, v in row.to_dict().items()}
            actual = row["company_response"]
        else:
            record = {
                "narrative": args.text,
                "product": args.product,
                "company": args.company,
                "issue": args.issue,
            }
        result = predict_one(bundle, record)
        reasons = top_contributions(bundle, prepare_records([record]), top_k=6)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Narrative: %s", str(record["narrative"])[:300])
    logger.info(
        "Model %s: relief probability %.1f%% -> %s (threshold %.1f%%)",
        result.model_name,
        100 * result.probability,
        "FLAG FOR REVIEW" if result.flagged else "standard queue",
        100 * result.threshold,
    )
    if actual is not None:
        logger.info("Actual outcome: %s", actual)
    for r in reasons:
        logger.info("  %-12s %+.3f  %s", r["direction"], r["contribution"], r["feature"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
