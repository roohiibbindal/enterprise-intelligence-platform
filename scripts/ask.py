"""Ask a question about your indexed documents; the answer cites file and page.

Usage:  python scripts\\ask.py "Can a debt collector call me at work?"
Index documents first with scripts\\ingest_documents.py. Add --json for machine output.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.rag.assistant import RAGAssistant

logger = logging.getLogger("ask")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    setup_logging("ask")
    assistant = RAGAssistant.from_config(get_config(), get_settings())
    if assistant.retriever.store.count() == 0:
        logger.error("The store is empty. Run: python scripts\\ingest_documents.py")
        return 1
    try:
        result = assistant.ask(args.question)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    if args.json:
        print(json.dumps(result.as_dict(), indent=2, default=str))
        return 0

    print("\n" + textwrap.fill(result.answer, width=100))
    if result.mode == "retrieval_only":
        shown = list(range(1, len(result.passages) + 1))
    else:
        shown = result.citations
    if shown:
        print("\nSources:")
        for n in shown:
            hit = result.passages[n - 1]
            print(f"  [{n}] {hit.filename}, {hit.page_label}")
    if result.unsupported:
        print("\nWarning: this answer cites none of the passages; treat it as unverified.")
    if result.llm:
        print(f"\n({result.llm.model}, {result.retrieval_seconds + result.llm.seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
