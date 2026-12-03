"""Index documents into the vector store (ChromaDB in artifacts\\chroma).

Usage (from the repository root, virtual environment active):

    python scripts\\ingest_documents.py                 # every PDF/DOCX/TXT under data\\documents
    python scripts\\ingest_documents.py path\\to\\file.pdf
    python scripts\\ingest_documents.py --list          # what is indexed
    python scripts\\ingest_documents.py --delete DOC_ID
    python scripts\\ingest_documents.py --reset         # empty the store, then index again

Files already indexed (same content) are skipped, so re-running is safe.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eip.config import get_config
from eip.embeddings.encoder import TextEmbedder
from eip.logging_setup import setup_logging
from eip.retrieval.ingest import find_documents, ingest_file
from eip.retrieval.retriever import chroma_dir
from eip.retrieval.vector_store import VectorStore

logger = logging.getLogger("ingest_documents")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--delete", metavar="DOC_ID")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    setup_logging("ingest_documents")
    cfg = get_config()
    store = VectorStore(chroma_dir(cfg), cfg.rag.embedding_model)

    if args.list:
        for d in store.list_documents():
            logger.info(
                "%s  %-70s %4d pages %5d chunks",
                d["doc_id"],
                d["filename"],
                d["pages"],
                d["chunks"],
            )
        logger.info("%d chunks in total (%s)", store.count(), cfg.rag.embedding_model)
        return 0
    if args.delete:
        removed = store.delete_document(args.delete)
        logger.info("Removed %d chunks for %s", removed, args.delete)
        return 0 if removed else 1
    if args.reset:
        store.reset()
        logger.info("Store emptied")

    files = args.paths or find_documents(cfg.paths.documents_dir)
    if not files:
        logger.error("No PDF, DOCX or TXT files found. Run: python scripts\\download_corpus.py")
        return 1
    embedder = TextEmbedder(cfg.rag.embedding_model, cfg.rag.query_prefix, cfg.rag.embed_batch_size)
    results = [ingest_file(Path(f), store, embedder, cfg) for f in files]
    for r in results:
        logger.info(
            "%-8s %-70s %s",
            r.status,
            r.filename,
            f"{r.pages} pages, {r.chunks} chunks, {r.seconds}s"
            if r.status == "added"
            else r.error or "already indexed",
        )
    logger.info("Store now holds %d chunks", store.count())
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
