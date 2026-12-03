"""ChromaDB vector store: chunks, their embeddings and citation metadata, on local disk.

One collection per embedding model, because vectors from different models cannot be
compared. The store lives in ``artifacts/chroma`` and survives restarts.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eip.retrieval.chunking import Chunk

logger = logging.getLogger(__name__)

_BATCH = 500


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    filename: str
    page: int
    page_label: str
    doc_id: str
    score: float  # cosine similarity (1 = identical direction)
    rerank_score: float | None = None


def collection_name(model_name: str) -> str:
    """Chroma collection names allow [a-zA-Z0-9._-]; one collection per embedding model."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name.split("/")[-1]).strip("-").lower()
    return f"docs-{slug}"[:60]


class VectorStore:
    def __init__(self, directory: Path, model_name: str) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(directory), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.model_name = model_name
        # embedding_function=None: we always pass our own vectors, so Chroma never
        # downloads its default model.
        self.collection = self.client.get_or_create_collection(
            name=collection_name(model_name),
            metadata={"hnsw:space": "cosine", "embedding_model": model_name},
            embedding_function=None,
        )

    def count(self) -> int:
        return self.collection.count()

    def has_document(self, doc_id: str) -> bool:
        return bool(self.collection.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        for start in range(0, len(chunks), _BATCH):
            batch = chunks[start : start + _BATCH]
            self.collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=embeddings[start : start + _BATCH].tolist(),
            )

    def delete_document(self, doc_id: str) -> int:
        ids = self.collection.get(where={"doc_id": doc_id})["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def list_documents(self) -> list[dict]:
        """One row per indexed document: id, file name, number of chunks and pages."""
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        docs: dict[str, dict] = {}
        for m in metas:
            d = docs.setdefault(
                m["doc_id"],
                {"doc_id": m["doc_id"], "filename": m["filename"], "chunks": 0, "pages": set()},
            )
            d["chunks"] += 1
            d["pages"].add(m["page"])
        return sorted(
            ({**d, "pages": len(d["pages"])} for d in docs.values()), key=lambda d: d["filename"]
        )

    def query(self, embedding: np.ndarray, k: int) -> list[Hit]:
        if self.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(
                chunk_id=cid,
                text=text,
                filename=meta["filename"],
                page=int(meta["page"]),
                page_label=meta["page_label"],
                doc_id=meta["doc_id"],
                score=round(1.0 - float(dist), 4),  # cosine distance -> similarity
            )
            for cid, text, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]

    def reset(self) -> None:
        """Delete every chunk of this model's collection."""
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.model_name},
            embedding_function=None,
        )
