"""Benchmark retrieval: embedding models, with and without reranking.

Usage:  python scripts\\evaluate_retrieval.py
Indexes the starter corpus into artifacts\\chroma_eval (once per model) and writes
reports\\rag\\retrieval_eval.md. Run scripts\\download_corpus.py first.
"""

from __future__ import annotations

import logging
import sys

from eip.config import PROJECT_ROOT, get_config
from eip.logging_setup import setup_logging
from eip.retrieval.corpus import starter_dir
from eip.retrieval.evaluate import load_eval_set, run_benchmark, write_benchmark_report

logger = logging.getLogger("evaluate_retrieval")

MODELS = [
    ("sentence-transformers/all-MiniLM-L6-v2", ""),
    ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
]


def main() -> int:
    setup_logging("evaluate_retrieval")
    cfg = get_config()
    if not any(starter_dir(cfg).glob("*.pdf")):
        logger.error("Starter corpus missing. Run: python scripts\\download_corpus.py")
        return 1
    questions = load_eval_set(PROJECT_ROOT / "eval" / "rag_eval_set.jsonl")
    report = run_benchmark(cfg, questions, MODELS)
    k = report["final_k"]
    for r in report["rows"]:
        logger.info(
            "%-42s rerank=%-5s hit@1 %.3f  hit@%d %.3f  hit@10 %.3f  MRR %.3f  %sms",
            r["embedding_model"],
            r["rerank"],
            r["hit@1"],
            k,
            r[f"hit@{k}"],
            r["hit@10"],
            r["mrr@10"],
            r["ms_per_query"],
        )
    path = write_benchmark_report(report, cfg.paths.reports_dir / "rag")
    logger.info("Best: %s | report: %s", report["best"], path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
