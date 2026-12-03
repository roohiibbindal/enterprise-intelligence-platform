"""Retrieval evaluation against the hand-written question set (``eval/rag_eval_set.jsonl``).

A retrieved chunk is relevant if it comes from the question's gold document and from
one of its gold pages. Metrics on the answerable questions:

* Hit@k: share of questions with at least one relevant chunk in the top k.
  Hit@final_k is what the LLM will actually see in Milestone 8.
* MRR@10: mean of 1 / rank of the first relevant chunk (0 if none in the top 10).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from eip.retrieval.vector_store import Hit

KS = (1, 3, 4, 10)


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def is_relevant(hit: Hit, question: dict[str, Any]) -> bool:
    return hit.filename == question["document"] and hit.page in question["pages"]


def first_relevant_rank(hits: list[Hit], question: dict[str, Any]) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if is_relevant(hit, question):
            return rank
    return None


def retrieval_metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    metrics = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    metrics["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return {k: round(v, 4) for k, v in metrics.items()}


def evaluate_retriever(retriever, questions: list[dict[str, Any]], k: int = 10) -> dict[str, Any]:
    answerable = [q for q in questions if q["answerable"]]
    ranks, misses, started = [], [], time.perf_counter()
    for q in answerable:
        hits = retriever.retrieve(q["question"], k=k)
        rank = first_relevant_rank(hits, q)
        ranks.append(rank)
        if rank is None:
            misses.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "top_result": f"{hits[0].filename} {hits[0].page_label}" if hits else None,
                }
            )
    return {
        **retrieval_metrics(ranks),
        "questions": len(answerable),
        "ms_per_query": round(1000 * (time.perf_counter() - started) / len(answerable), 1),
        "misses_at_10": misses,
    }


def run_benchmark(
    cfg, questions: list[dict[str, Any]], models: list[tuple[str, str]]
) -> dict[str, Any]:
    """Compare embedding models, each with and without reranking, on the starter corpus.

    Uses its own store (``artifacts/chroma_eval``) holding only the starter corpus, so
    your own uploaded documents never change the benchmark.
    """
    from eip.embeddings.encoder import TextEmbedder
    from eip.retrieval.corpus import starter_dir
    from eip.retrieval.ingest import find_documents, ingest_file
    from eip.retrieval.reranker import Reranker
    from eip.retrieval.retriever import Retriever
    from eip.retrieval.vector_store import VectorStore

    rag = cfg.rag
    reranker = Reranker(rag.reranker_model)
    rows = []
    for model_name, prefix in models:
        embedder = TextEmbedder(model_name, prefix, rag.embed_batch_size)
        store = VectorStore(cfg.paths.artifacts_dir / "chroma_eval", model_name)
        started = time.perf_counter()
        results = [ingest_file(p, store, embedder, cfg) for p in find_documents(starter_dir(cfg))]
        index_seconds = round(time.perf_counter() - started, 1)
        for use_rerank in (False, True):
            retriever = Retriever(
                store,
                embedder,
                reranker if use_rerank else None,
                top_k=rag.top_k,
                final_k=rag.final_k,
            )
            metrics = evaluate_retriever(retriever, questions, k=rag.top_k)
            rows.append(
                {
                    "embedding_model": model_name,
                    "rerank": use_rerank,
                    "chunks": store.count(),
                    "index_seconds": index_seconds,
                    "newly_indexed": sum(r.status == "added" for r in results),
                    **metrics,
                }
            )
    best = max(rows, key=lambda r: (r[f"hit@{rag.final_k}"], r["mrr@10"]))
    return {
        "rows": rows,
        "best": {"embedding_model": best["embedding_model"], "rerank": best["rerank"]},
        "final_k": rag.final_k,
        "top_k": rag.top_k,
    }


def _index_time(row: dict) -> str:
    """Indexing time, or 'reused' when the index already existed and nothing was embedded."""
    return str(row["index_seconds"]) if row.get("newly_indexed") else "reused"


def write_benchmark_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    k = report["final_k"]
    lines = [
        "# Retrieval evaluation",
        "",
        f"{report['rows'][0]['questions']} answerable questions from `eval/rag_eval_set.jsonl`, "
        "each with a gold document and page verified against the source PDF. A retrieved "
        "chunk counts if it is from the gold page. "
        f"Hit@{k} is what the LLM sees (final_k={k}); reranking re-orders the top "
        f"{report['top_k']} candidates.",
        "",
        f"| Embedding model | Rerank | Hit@1 | Hit@3 | Hit@{k} | Hit@10 | MRR@10 | ms/query | "
        "Chunks | Index time (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {r['embedding_model']} | {'yes' if r['rerank'] else 'no'} | {r['hit@1']:.3f} | "
            f"{r['hit@3']:.3f} | {r[f'hit@{k}']:.3f} | {r['hit@10']:.3f} | {r['mrr@10']:.3f} | "
            f"{r['ms_per_query']} | {r['chunks']:,} | {_index_time(r)} |"
            for r in report["rows"]
        ],
        "",
        f"**Best (by Hit@{k}, then MRR):** `{report['best']['embedding_model']}`, "
        f"rerank={report['best']['rerank']}.",
        "",
        "## Questions with no relevant chunk in the top 10",
        "",
    ]
    for r in report["rows"]:
        if r["misses_at_10"]:
            lines.append(f"**{r['embedding_model']}, rerank={r['rerank']}**")
            lines += [
                f"- {m['id']}: {m['question']} (top result: {m['top_result']})"
                for m in r["misses_at_10"]
            ]
            lines.append("")
    path = out_dir / "retrieval_eval.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
