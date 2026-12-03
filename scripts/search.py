"""Search the indexed documents and show the best chunks with their sources.

Usage:  python scripts\\search.py "How long does a bank have to investigate an error?"
        python scripts\\search.py "..." --no-rerank --k 6
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap

from eip.config import get_config
from eip.logging_setup import setup_logging
from eip.retrieval.retriever import Retriever

logger = logging.getLogger("search")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--k", type=int)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    setup_logging("search")
    retriever = Retriever.from_config(get_config(), rerank=False if args.no_rerank else None)
    if retriever.store.count() == 0:
        logger.error("The store is empty. Run: python scripts\\ingest_documents.py")
        return 1
    for i, hit in enumerate(retriever.retrieve(args.question, k=args.k), 1):
        rerank = f", rerank {hit.rerank_score:+.2f}" if hit.rerank_score is not None else ""
        print(f"\n[{i}] {hit.filename} {hit.page_label} (similarity {hit.score:.3f}{rerank})")
        print(textwrap.fill(hit.text[:600], width=100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
