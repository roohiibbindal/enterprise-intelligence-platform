"""Cross-encoder reranking: re-score (question, chunk) pairs jointly.

The embedding search compares a question vector with chunk vectors computed separately.
A cross-encoder reads the question and each candidate chunk together, which is slower
but more precise, so it is applied only to the top few candidates.
"""

from __future__ import annotations

from dataclasses import replace

from eip.retrieval.vector_store import Hit


class Reranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(self, question: str, hits: list[Hit], keep: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(question, h.text) for h in hits], show_progress_bar=False)
        rescored = [
            replace(h, rerank_score=round(float(s), 4)) for h, s in zip(hits, scores, strict=True)
        ]
        return sorted(rescored, key=lambda h: h.rerank_score, reverse=True)[:keep]
