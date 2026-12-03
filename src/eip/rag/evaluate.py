"""End-to-end evaluation of the RAG assistant on ``eval/rag_eval_set.jsonl``.

Answerable questions (30) are scored with hand-written key facts: short patterns that a
correct answer must contain (``10 business days``), each verified to appear on the gold
page. Matching is automatic and deliberately lenient, so it measures whether the key
fact is there, not how well the answer is written; ``rag_answers.md`` lists every answer
for reading.

* correct    - not a refusal, and every key fact is in the answer
* supported  - correct, and every key fact is also in the passages the answer cites,
               so the fact came from the documents, not the model's memory
* refused    - said the documents do not answer; split by whether retrieval had found
               the gold page (a refusal after a retrieval miss is the right behaviour)

Unanswerable questions (10): the right behaviour is to refuse; anything else is counted
as a hallucinated answer.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

from eip.rag.assistant import RAGAnswer
from eip.retrieval.evaluate import is_relevant


def facts_found(text: str, patterns: list[str]) -> list[bool]:
    return [bool(re.search(p, text, re.IGNORECASE)) for p in patterns]


def score_answer(question: dict, answer: RAGAnswer) -> dict[str, Any]:
    """Per-question record: what happened and whether it was right."""
    gold_positions = (
        [i for i, h in enumerate(answer.passages, 1) if is_relevant(h, question)]
        if question["answerable"]
        else []
    )
    row: dict[str, Any] = {
        "id": question["id"],
        "question": question["question"],
        "answerable": question["answerable"],
        "answer": answer.answer,
        "refused": answer.refused,
        "citations": answer.citations,
        "invalid_citations": answer.invalid_citations,
        "unsupported": answer.unsupported,
        "passages": [f"{h.filename} {h.page_label}" for h in answer.passages],
        "gold_retrieved": bool(gold_positions),
        "gold_cited": bool(set(gold_positions) & set(answer.citations)),
        "seconds": round(answer.retrieval_seconds + (answer.llm.seconds if answer.llm else 0), 2),
        "tokens_per_second": answer.llm.tokens_per_second if answer.llm else None,
        "completion_tokens": answer.llm.completion_tokens if answer.llm else None,
    }
    if question["answerable"]:
        in_answer = facts_found(answer.answer, question["key_facts"])
        cited_text = " ".join(h.text for h in answer.cited_passages)
        in_cited = facts_found(cited_text, question["key_facts"])
        row["reference_answer"] = question["reference_answer"]
        row["correct"] = not answer.refused and all(in_answer)
        row["supported"] = row["correct"] and all(in_cited)
    return row


def _rate(rows: list[dict], key: str) -> float | None:
    return round(sum(bool(r[key]) for r in rows) / len(rows), 3) if rows else None


def summarize(rows: list[dict]) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    found = [r for r in answerable if r["gold_retrieved"]]
    missed = [r for r in answerable if not r["gold_retrieved"]]
    answered = [r for r in rows if not r["refused"]]
    seconds = sorted(r["seconds"] for r in rows)
    speeds = [r["tokens_per_second"] for r in rows if r["tokens_per_second"]]
    return {
        "questions": len(rows),
        "answerable": {
            "n": len(answerable),
            "correct": _rate(answerable, "correct"),
            "supported": _rate(answerable, "supported"),
            "refused": _rate(answerable, "refused"),
            "gold_retrieved": len(found),
            "refused_when_gold_retrieved": _rate(found, "refused"),
            "refused_when_gold_missed": _rate(missed, "refused"),
            "correct_when_gold_retrieved": _rate(found, "correct"),
            "gold_cited_when_retrieved": _rate(
                [r for r in found if not r["refused"]], "gold_cited"
            ),
        },
        "unanswerable": {
            "n": len(unanswerable),
            "correctly_refused": _rate(unanswerable, "refused"),
            "hallucinated": round(1 - _rate(unanswerable, "refused"), 3) if unanswerable else None,
        },
        "citations": {
            "answers_without_citation": sum(r["unsupported"] for r in answered),
            "answers_with_invalid_citation": sum(bool(r["invalid_citations"]) for r in answered),
            "answered": len(answered),
        },
        "latency": {
            "median_seconds": round(statistics.median(seconds), 1) if seconds else None,
            "p90_seconds": round(seconds[int(0.9 * (len(seconds) - 1))], 1) if seconds else None,
            "median_tokens_per_second": round(statistics.median(speeds), 1) if speeds else None,
        },
    }


def flat_metrics(summary: dict[str, Any]) -> dict[str, float]:
    """Numeric metrics as flat names, for MLflow."""
    out = {}
    for section in ("answerable", "unanswerable", "citations", "latency"):
        for key, value in summary[section].items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                out[f"{section}.{key}"] = float(value)
    return out


def write_rag_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    s, run = report["summary"], report["run"]
    a, u, c, lat = s["answerable"], s["unanswerable"], s["citations"], s["latency"]

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{100 * x:.0f}%"

    lines = [
        "# RAG answer evaluation",
        "",
        f"Model `{run['model']}` ({run['provider']}), prompt `{run['prompt_version']}`, "
        f"retrieval `{run['embedding_model']}` + rerank={run['rerank']}, "
        f"{run['final_k']} passages per question, temperature {run['temperature']}.",
        "",
        "| Measure | Result |",
        "| --- | ---: |",
        f"| Answerable questions answered correctly (all key facts) | "
        f"{pct(a['correct'])} ({round(a['correct'] * a['n'])}/{a['n']}) |",
        f"| ... and supported by the cited passages | {pct(a['supported'])} |",
        f"| Answerable questions refused | {pct(a['refused'])} |",
        f"| ... when retrieval found the gold page ({a['gold_retrieved']} questions) | "
        f"{pct(a['refused_when_gold_retrieved'])} |",
        f"| ... when retrieval missed it ({a['n'] - a['gold_retrieved']} questions) | "
        f"{pct(a['refused_when_gold_missed'])} |",
        f"| Correct when retrieval found the gold page | {pct(a['correct_when_gold_retrieved'])} |",
        f"| Answers that cite the gold passage (when retrieved) | "
        f"{pct(a['gold_cited_when_retrieved'])} |",
        f"| Unanswerable questions correctly refused | {pct(u['correctly_refused'])} "
        f"({round(u['correctly_refused'] * u['n'])}/{u['n']}) |",
        f"| Answers with no citation | {c['answers_without_citation']} of {c['answered']} |",
        f"| Answers citing a passage that does not exist | "
        f"{c['answers_with_invalid_citation']} of {c['answered']} |",
        f"| Seconds per question (median / p90) | {lat['median_seconds']} / {lat['p90_seconds']} |",
        f"| Generation speed (median tokens/s) | {lat['median_tokens_per_second']} |",
        "",
        "Key-fact matching is automatic and lenient: it checks that the deciding fact is in the "
        "answer, not that every sentence is right. Read `rag_answers.md` before quoting these "
        "numbers.",
        "",
        "## Not correct",
        "",
    ]
    for r in report["rows"]:
        wrong = (r["answerable"] and not r["correct"]) or (not r["answerable"] and not r["refused"])
        if wrong:
            why = "refused" if r["refused"] else "answered" if not r["answerable"] else "key fact"
            lines.append(
                f"- {r['id']} ({why}; gold page retrieved: {r.get('gold_retrieved')}): "
                f"{r['question']}"
            )
    (out_dir / "rag_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    answers = ["# Every answer (for reading)", ""]
    for r in report["rows"]:
        verdict = (
            ("correct" if r["correct"] else "NOT correct")
            if r["answerable"]
            else ("refused (right)" if r["refused"] else "ANSWERED an unanswerable question")
        )
        answers += [
            f"## {r['id']}: {r['question']}",
            "",
            f"**Verdict:** {verdict}. "
            f"**Reference:** {r.get('reference_answer') or '(not answerable)'}",
            "",
            r["answer"],
            "",
            "Passages: " + "; ".join(f"[{i}] {p}" for i, p in enumerate(r["passages"], 1)),
            "",
        ]
    (out_dir / "rag_answers.md").write_text("\n".join(answers), encoding="utf-8")
    return out_dir / "rag_eval.md"
