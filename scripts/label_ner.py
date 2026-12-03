"""Hand-label entities in a sample of test narratives (for the NER evaluation).

Usage (from the repository root, virtual environment active):

    python scripts\\label_ner.py            # start, or continue where you stopped
    python scripts\\label_ner.py --blind    # new sample without the model's suggestions
    python scripts\\label_ner.py --new      # discard labels and draw a new sample

Labels are saved to data\\labels\\ner_labels.jsonl after every narrative.
Then run: python scripts\\train_nlp.py --ner-only
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config
from eip.data.pipeline import load_split
from eip.logging_setup import setup_logging
from eip.nlp.labeling import create_sample, labels_path, read_labels, run_session, write_labels

logger = logging.getLogger("label_ner")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blind", action="store_true", help="do not show model suggestions")
    parser.add_argument("--new", action="store_true", help="discard labels, draw a new sample")
    args = parser.parse_args()

    setup_logging("label_ner")
    cfg = get_config()
    path = labels_path(cfg.paths.labels_dir)
    if args.blind and path.is_file() and not args.new:
        logger.warning("--blind applies to a new sample only; add --new to start over blind.")
    if args.new or not read_labels(path):
        from eip.nlp.ner import EntityExtractor

        logger.info(
            "Drawing %d test narratives and running the extractor ...", cfg.nlp.ner_label_sample
        )
        records = create_sample(
            load_split(cfg, "test", columns=["complaint_id", "narrative"]),
            cfg.nlp.ner_label_sample,
            cfg.data.random_seed,
            EntityExtractor(cfg.nlp.spacy_model),
            blind=args.blind,
        )
        write_labels(path, records)
    counts = run_session(path)
    logger.info("Saved %s: %s", path, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
