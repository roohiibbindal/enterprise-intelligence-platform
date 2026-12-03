"""Evaluate the full RAG assistant (retrieval + LLM) on eval\\rag_eval_set.jsonl.

Usage:  python scripts\\evaluate_rag.py              # all 40 questions (15-45 min on CPU)
        python scripts\\evaluate_rag.py --limit 5    # quick check on 5 + 5 questions
        python scripts\\evaluate_rag.py --resume     # continue a run that stopped
Each finished question is saved to reports\\rag\\rag_eval_progress.jsonl, so a stopped
run loses nothing: --resume skips the questions already answered with the same settings.
Needs the starter corpus indexed (scripts\\ingest_documents.py) and the LLM running
(scripts\\check_llm.py). Writes reports\\rag\\rag_eval.md, rag_answers.md and rag_eval.json
and logs the run to MLflow (experiment "rag-eval").
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import mlflow

from eip.config import PROJECT_ROOT, get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.rag.assistant import RAGAssistant
from eip.rag.evaluate import flat_metrics, score_answer, summarize, write_rag_report
from eip.rag.prompts import SYSTEM_PROMPT
from eip.retrieval.evaluate import load_eval_set
from eip.tracking.mlflow_utils import setup_mlflow

logger = logging.getLogger("evaluate_rag")


def load_progress(path: Path, run_key: dict) -> dict[str, dict]:
    """Rows saved by an earlier run with the same model, prompt and retrieval settings."""
    if not path.is_file():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["run_key"] == run_key:
                rows[entry["row"]["id"]] = entry["row"]
    return rows


def save_progress(path: Path, run_key: dict, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"run_key": run_key, "row": row}) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N answerable and N unanswerable")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip questions already done")
    args = parser.parse_args()

    setup_logging("evaluate_rag")
    cfg, settings = get_config(), get_settings()
    questions = load_eval_set(PROJECT_ROOT / "eval" / "rag_eval_set.jsonl")
    if args.limit:
        questions = [q for q in questions if q["answerable"]][: args.limit] + [
            q for q in questions if not q["answerable"]
        ][: args.limit]

    assistant = RAGAssistant.from_config(cfg, settings)
    indexed = {d["filename"] for d in assistant.retriever.store.list_documents()}
    missing = {c.file for c in cfg.rag.starter_corpus} - indexed
    if missing:
        logger.error(
            "Starter documents not indexed: %s. Run: python scripts\\download_corpus.py"
            " then python scripts\\ingest_documents.py",
            sorted(missing),
        )
        return 1
    if assistant.llm is None:
        logger.error("LLM_PROVIDER=none: there is no LLM to evaluate.")
        return 1
    try:
        assistant.llm.check()
    except EIPError as exc:
        logger.error("%s", exc)
        return 1

    run_key = {
        "model": settings.llm_model,
        "prompt": assistant.prompt_version,
        "embedding": cfg.rag.embedding_model,
        "rerank": cfg.rag.rerank,
        "final_k": cfg.rag.final_k,
    }
    progress_path = cfg.paths.reports_dir / "rag" / "rag_eval_progress.jsonl"
    done = load_progress(progress_path, run_key) if args.resume else {}
    if args.resume:
        logger.info("Resuming: %d of %d questions already done", len(done), len(questions))
    else:
        progress_path.unlink(missing_ok=True)

    rows = []
    for i, q in enumerate(questions, 1):
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        try:
            answer = assistant.ask(q["question"])
        except EIPError as exc:
            logger.error("%s: %s", q["id"], exc)
            logger.error("Progress is saved. Fix the problem, then run with --resume.")
            return 1
        row = score_answer(q, answer)
        save_progress(progress_path, run_key, row)
        rows.append(row)
        verdict = (
            ("correct" if row["correct"] else "not correct")
            if q["answerable"]
            else ("refused (right)" if row["refused"] else "ANSWERED (wrong)")
        )
        logger.info(
            "[%2d/%d] %s %-16s %5.1f s%s",
            i,
            len(questions),
            q["id"],
            verdict,
            row["seconds"],
            "  (refused)" if row["refused"] and q["answerable"] else "",
        )

    run = {
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "prompt_version": assistant.prompt_version,
        "embedding_model": cfg.rag.embedding_model,
        "rerank": cfg.rag.rerank,
        "final_k": cfg.rag.final_k,
        "temperature": cfg.llm.temperature,
        "max_tokens": cfg.llm.max_tokens,
        "questions": len(rows),
    }
    report = {"run": run, "summary": summarize(rows), "rows": rows}
    path = write_rag_report(report, cfg.paths.reports_dir / "rag")
    summary = report["summary"]
    logger.info(
        "Answerable: correct %s, supported %s, refused %s | unanswerable refused %s | median %s s",
        summary["answerable"]["correct"],
        summary["answerable"]["supported"],
        summary["answerable"]["refused"],
        summary["unanswerable"]["correctly_refused"],
        summary["latency"]["median_seconds"],
    )

    if not args.no_mlflow:
        setup_mlflow(cfg, settings, "rag-eval")
        with mlflow.start_run(run_name=f"{settings.llm_model}-{assistant.prompt_version}"):
            mlflow.log_params(run)
            mlflow.log_metrics(flat_metrics(summary))
            for name in ("rag_eval.md", "rag_answers.md", "rag_eval.json"):
                mlflow.log_artifact(str(path.parent / name))
            with tempfile.TemporaryDirectory() as tmp:  # the exact prompt used, for comparison
                prompt = Path(tmp) / "system_prompt.txt"
                prompt.write_text(SYSTEM_PROMPT, encoding="utf-8")
                mlflow.log_artifact(str(prompt))
    logger.info("Report: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
