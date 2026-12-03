"""End-to-end retrieval with the real embedding model and reranker.

Skipped automatically when the models have not been downloaded yet (run
``python scripts\\ingest_documents.py`` once and they are cached).
"""

from __future__ import annotations

import pytest
from huggingface_hub import try_to_load_from_cache

from eip.config import get_config
from eip.embeddings.encoder import TextEmbedder
from eip.retrieval.ingest import ingest_file
from eip.retrieval.reranker import Reranker
from eip.retrieval.retriever import Retriever
from eip.retrieval.vector_store import VectorStore
from tests.conftest import make_pdf

CFG = get_config().rag


def _cached(repo: str) -> bool:
    return isinstance(try_to_load_from_cache(repo, "config.json"), str)


pytestmark = pytest.mark.skipif(
    not (_cached(CFG.embedding_model) and _cached(CFG.reranker_model)),
    reason="embedding/reranker models not downloaded yet",
)


def test_real_models_find_the_right_page(tmp_path):
    pages = [
        "Error resolution. After a consumer reports an error on an electronic fund transfer, "
        "the financial institution must investigate and decide within ten business days.",
        "Overdraft services. A bank may not charge an overdraft fee on ATM or one-time debit card "
        "transactions unless the consumer has affirmatively opted in to the service.",
        "Debt collection. A debt collector may not contact a consumer at an unusual time, "
        "generally before eight in the morning or after nine at night local time.",
    ]
    cfg = get_config()
    embedder = TextEmbedder(CFG.embedding_model, CFG.query_prefix, CFG.embed_batch_size)
    store = VectorStore(tmp_path / "chroma", CFG.embedding_model)
    result = ingest_file(make_pdf(tmp_path / "rules.pdf", pages), store, embedder, cfg)
    assert result.status == "added" and result.chunks == 3

    retriever = Retriever(store, embedder, Reranker(CFG.reranker_model), top_k=3, final_k=2)
    questions = {
        "Can my bank charge me an overdraft fee if I never signed up for it?": 2,
        "How long does the bank have to look into a mistake on my transfer?": 1,
        "Is a collector allowed to phone me at 10 pm?": 3,
    }
    for question, page in questions.items():
        hits = retriever.retrieve(question)
        assert hits[0].page == page, question
        assert hits[0].rerank_score is not None
