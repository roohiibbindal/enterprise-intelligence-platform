"""Question -> most relevant chunks, with optional cross-encoder reranking."""

from __future__ import annotations

from eip.config import AppConfig
from eip.embeddings.encoder import TextEmbedder
from eip.retrieval.reranker import Reranker
from eip.retrieval.vector_store import Hit, VectorStore


def chroma_dir(cfg: AppConfig):
    return cfg.paths.artifacts_dir / "chroma"


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: TextEmbedder,
        reranker: Reranker | None,
        top_k: int,
        final_k: int,
    ) -> None:
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.top_k, self.final_k = top_k, final_k

    @classmethod
    def from_config(cls, cfg: AppConfig, rerank: bool | None = None) -> Retriever:
        rag = cfg.rag
        embedder = TextEmbedder(rag.embedding_model, rag.query_prefix, rag.embed_batch_size)
        use_rerank = rag.rerank if rerank is None else rerank
        return cls(
            VectorStore(chroma_dir(cfg), rag.embedding_model),
            embedder,
            Reranker(rag.reranker_model) if use_rerank else None,
            rag.top_k,
            rag.final_k,
        )

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        """Top ``k`` chunks (default ``final_k``), best first."""
        k = k or self.final_k
        candidates = self.store.query(self.embedder.embed_query(question), max(self.top_k, k))
        if self.reranker is not None:
            return self.reranker.rerank(question, candidates, k)
        return candidates[:k]
