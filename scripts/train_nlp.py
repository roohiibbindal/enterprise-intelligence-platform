"""Train the product router and write the entity-extraction report.

Usage (from the repository root, virtual environment active):

    python scripts\\train_nlp.py                    # router + NER report
    python scripts\\train_nlp.py --with-embeddings  # also MiniLM router (needs M5 cache)
    python scripts\\train_nlp.py --ner-only         # only the NER report (after labelling)
    python scripts\\train_nlp.py --route "My bank charged me twice for one purchase"
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging

logger = logging.getLogger("train_nlp")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--ner-only", action="store_true")
    parser.add_argument("--route", metavar="TEXT", help="route one narrative and show entities")
    args = parser.parse_args()

    setup_logging("train_nlp")
    cfg = get_config()
    try:
        if args.route:
            from eip.nlp.classify import load_router, route
            from eip.nlp.ner import EntityExtractor

            for s in route(load_router(), args.route):
                logger.info("  %-55s %.1f%%", s["product"], 100 * s["score"])
            for e in EntityExtractor(cfg.nlp.spacy_model).extract(args.route):
                logger.info("  %-12s %-30s -> %s", e.label, e.text, e.canonical)
            return 0
        if not args.ner_only:
            from eip.nlp.classify import train_router

            report = train_router(cfg, get_settings(), include_embeddings=args.with_embeddings)
            for m in report["models"]:
                logger.info(
                    "%-16s val macro-F1 %.4f | test macro-F1 %.4f | accuracy %.4f | top-2 %.4f",
                    m["name"],
                    m["val_macro_f1"],
                    m["test"]["macro_f1"],
                    m["test"]["accuracy"],
                    m["test"]["top2_accuracy"],
                )
            logger.info("Router champion: %s", report["champion"])

        from eip.nlp.ner_report import run_ner_report

        ner = run_ner_report(cfg)
        logger.info(
            "NER on %d test narratives: share with entity %s",
            ner["sample_rows"],
            ner["share_with_entity"],
        )
        if ner["evaluation"]:
            o = ner["evaluation"]["overall"]
            logger.info(
                "NER vs hand labels: precision %.3f recall %.3f F1 %.3f",
                o["precision"],
                o["recall"],
                o["f1"],
            )
        else:
            logger.info("No hand labels yet: run python scripts\\label_ner.py")
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Reports: reports/nlp/router_report.md and reports/nlp/ner_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
