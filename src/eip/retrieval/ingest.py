"""Index documents: load -> clean -> chunk (by model tokens) -> embed -> store."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from eip.config import AppConfig
from eip.embeddings.encoder import TextEmbedder
from eip.exceptions import DocumentProcessingError
from eip.retrieval.chunking import chunk_document
from eip.retrieval.loaders import SUPPORTED_SUFFIXES, file_id, load_document
from eip.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    filename: str
    status: str  # "added", "skipped" (already indexed) or "failed"
    doc_id: str | None = None
    pages: int = 0
    chunks: int = 0
    seconds: float = 0.0
    error: str | None = None


def find_documents(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def ingest_file(
    path: Path, store: VectorStore, embedder: TextEmbedder, cfg: AppConfig
) -> IngestResult:
    """Index one file; never raises for a bad document (the result says what went wrong)."""
    started = time.perf_counter()
    rag = cfg.rag
    try:
        doc_id = file_id(Path(path).read_bytes())
        if store.has_document(doc_id):
            return IngestResult(Path(path).name, "skipped", doc_id)
        document = load_document(Path(path))
        chunks = chunk_document(
            document,
            max_len=min(rag.chunk_tokens, embedder.max_tokens - 2),  # 2 special tokens
            overlap=rag.chunk_overlap_tokens,
            min_words=rag.min_chunk_words,
            length=embedder.token_length,
        )
        if not chunks:
            raise DocumentProcessingError(f"{document.filename}: no chunks long enough to index")
        store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
        result = IngestResult(
            document.filename,
            "added",
            document.doc_id,
            len(document.pages),
            len(chunks),
            round(time.perf_counter() - started, 1),
        )
        logger.info(
            "Indexed %s: %d pages, %d chunks in %.0fs",
            result.filename,
            result.pages,
            result.chunks,
            result.seconds,
        )
        return result
    except (DocumentProcessingError, OSError) as exc:
        logger.warning("Could not index %s: %s", Path(path).name, exc)
        return IngestResult(Path(path).name, "failed", error=str(exc))
