"""Tests for the vector store, ingestion, retriever and retrieval metrics (fake embedder)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from eip.config import get_config
from eip.retrieval.evaluate import first_relevant_rank, load_eval_set, retrieval_metrics
from eip.retrieval.ingest import ingest_file
from eip.retrieval.retriever import Retriever
from eip.retrieval.vector_store import Hit, VectorStore, collection_name
from tests.conftest import FakeEmbedder, make_pdf

# Each page has at least min_chunk_words (15) words so it becomes exactly one chunk.
PAGES = [
    "Error resolution. The bank must investigate a reported account error within ten business "
    "days of notice.",
    "Overdraft fees on debit card and ATM transactions require the consumer to opt in before any "
    "fee applies.",
    "Debt collectors may not call a consumer before eight in the morning or after nine at night.",
]


@pytest.fixture
def indexed(tmp_path):
    cfg = get_config()
    store = VectorStore(tmp_path / "chroma", "fake-embedder")
    embedder = FakeEmbedder()
    path = make_pdf(tmp_path / "manual.pdf", PAGES)
    result = ingest_file(path, store, embedder, cfg)
    return cfg, store, embedder, path, result


def test_collection_name_is_chroma_safe():
    assert collection_name("BAAI/bge-small-en-v1.5") == "docs-bge-small-en-v1-5"


def test_ingest_then_skip_duplicate(indexed):
    cfg, store, embedder, path, result = indexed
    assert result.status == "added" and result.pages == 3 and result.chunks == 3
    assert store.has_document(result.doc_id)
    again = ingest_file(path, store, embedder, cfg)
    assert again.status == "skipped" and store.count() == 3


def test_failed_file_does_not_raise(tmp_path, indexed):
    cfg, store, embedder, *_ = indexed
    (tmp_path / "bad.pdf").write_bytes(b"garbage")
    result = ingest_file(tmp_path / "bad.pdf", store, embedder, cfg)
    assert result.status == "failed" and result.error


def test_query_returns_citations(indexed):
    _, store, embedder, *_ = indexed
    hits = store.query(embedder.embed_query("opt in overdraft fees debit card"), k=2)
    assert hits[0].page == 2 and hits[0].page_label == "p. 2"
    assert hits[0].filename == "manual.pdf" and 0 < hits[0].score <= 1


def test_list_and_delete(indexed):
    _, store, _, _, result = indexed
    docs = store.list_documents()
    assert docs == [{"doc_id": result.doc_id, "filename": "manual.pdf", "chunks": 3, "pages": 3}]
    assert store.delete_document(result.doc_id) == 3
    assert store.count() == 0 and store.list_documents() == []


def test_store_persists_across_instances(indexed, tmp_path):
    reopened = VectorStore(tmp_path / "chroma", "fake-embedder")
    assert reopened.count() == 3


def test_retriever_with_reranker(indexed):
    _, store, embedder, *_ = indexed

    class ReverseReranker:  # puts the lowest-similarity hit first
        def rerank(self, question, hits, keep):
            ranked = sorted(hits, key=lambda h: h.score)
            return [replace(h, rerank_score=float(i)) for i, h in enumerate(ranked)][:keep]

    plain = Retriever(store, embedder, None, top_k=3, final_k=1).retrieve("opt in overdraft")
    reranked = Retriever(store, embedder, ReverseReranker(), top_k=3, final_k=1).retrieve(
        "opt in overdraft"
    )
    assert plain[0].page == 2 and reranked[0].page != 2 and reranked[0].rerank_score == 0.0


def test_empty_store_returns_nothing(tmp_path):
    store = VectorStore(tmp_path / "empty", "fake-embedder")
    assert store.query(FakeEmbedder().embed_query("anything"), k=4) == []


def test_metrics_and_ranks():
    q = {"document": "a.pdf", "pages": [3]}
    hit = lambda f, p: Hit("id", "t", f, p, f"p. {p}", "d", 0.5)  # noqa: E731
    assert first_relevant_rank([hit("a.pdf", 1), hit("b.pdf", 3), hit("a.pdf", 3)], q) == 3
    m = retrieval_metrics([1, 3, None, 12])
    assert m["hit@1"] == 0.25 and m["hit@4"] == 0.5 and m["hit@10"] == 0.5
    assert m["mrr@10"] == pytest.approx((1 + 1 / 3) / 4, abs=1e-4)


def test_eval_set_is_well_formed():
    from eip.config import PROJECT_ROOT

    rows = load_eval_set(PROJECT_ROOT / "eval" / "rag_eval_set.jsonl")
    assert len(rows) == 40 and len({r["id"] for r in rows}) == 40
    answerable = [r for r in rows if r["answerable"]]
    assert len(answerable) == 30
    assert all(r["pages"] and r["evidence"] and r["reference_answer"] for r in answerable)
    starter = {c.file for c in get_config().rag.starter_corpus}
    assert {r["document"] for r in answerable} <= starter
    assert all(not r["pages"] and r["absent"] for r in rows if not r["answerable"])
    json.dumps(rows)  # serializable
