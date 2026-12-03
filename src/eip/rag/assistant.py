"""Question -> retrieved passages -> LLM answer with checked citations."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from eip.config import AppConfig, Settings
from eip.llm.client import ChatClient, ChatResult, make_chat_client
from eip.rag.prompts import PROMPT_VERSION, build_messages
from eip.retrieval.retriever import Retriever
from eip.retrieval.vector_store import Hit

logger = logging.getLogger(__name__)

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


@dataclass
class RAGAnswer:
    question: str
    answer: str
    mode: str  # "llm" | "retrieval_only" (no LLM configured) | "no_passages"
    refused: bool
    citations: list[int] = field(default_factory=list)  # valid passage numbers, 1-based
    invalid_citations: list[int] = field(default_factory=list)
    passages: list[Hit] = field(default_factory=list)
    retrieval_seconds: float = 0.0
    llm: ChatResult | None = None

    @property
    def unsupported(self) -> bool:
        """An answer (not a refusal) that cites no passage it was given."""
        return self.mode == "llm" and not self.refused and not self.citations

    @property
    def cited_passages(self) -> list[Hit]:
        return [self.passages[n - 1] for n in self.citations]

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["unsupported"] = self.unsupported
        data["sources"] = [
            {"n": n, "filename": h.filename, "page": h.page, "page_label": h.page_label}
            for n, h in zip(self.citations, self.cited_passages, strict=True)
        ]
        return data


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Passage numbers cited as [n] or [n, m]: (valid in order of first use, invalid)."""
    valid, invalid = [], []
    for group in _CITATION.findall(text):
        for number in (int(x) for x in re.split(r"[,;]", group)):
            target = valid if 1 <= number <= n_passages else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


# Reworded refusals small models produce ("The provided documents do not contain the
# answer..."). Only checked in the first sentence, so an answer that later notes a gap
# ("they do not specify X, but ...") still counts as an answer.
_REWORDED_REFUSAL = re.compile(
    r"\b(documents?|passages?|provided text|context|sources?)\b[^.]{0,40}?\b(do|does)\s+not\s+"
    r"(answer|contain|provide|include|address|mention|specify|say)",
    re.IGNORECASE,
)


def is_refusal(text: str, refusal_text: str) -> bool:
    """True when the model said the documents do not answer the question."""
    core = re.sub(r"[^a-z ]", "", refusal_text.lower()).replace("the documents ", "")
    if core.strip() in re.sub(r"[^a-z ]", "", text.lower()):
        return True
    first_sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return bool(_REWORDED_REFUSAL.search(first_sentence))


class RAGAssistant:
    def __init__(self, retriever: Retriever, llm: ChatClient | None, refusal_text: str) -> None:
        self.retriever, self.llm, self.refusal_text = retriever, llm, refusal_text

    @classmethod
    def from_config(cls, cfg: AppConfig, settings: Settings) -> RAGAssistant:
        return cls(
            Retriever.from_config(cfg), make_chat_client(settings, cfg.llm), cfg.llm.refusal_text
        )

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def ask(self, question: str) -> RAGAnswer:
        start = time.perf_counter()
        hits = self.retriever.retrieve(question)
        retrieval_seconds = round(time.perf_counter() - start, 2)
        if not hits:
            return RAGAnswer(
                question,
                self.refusal_text,
                "no_passages",
                True,
                retrieval_seconds=retrieval_seconds,
            )
        if self.llm is None:
            return RAGAnswer(
                question,
                "No LLM is configured (LLM_PROVIDER=none). The most relevant passages are listed.",
                "retrieval_only",
                False,
                passages=hits,
                retrieval_seconds=retrieval_seconds,
            )
        result = self.llm.chat(build_messages(question, hits, self.refusal_text))
        refused = is_refusal(result.text, self.refusal_text)
        valid, invalid = ([], []) if refused else parse_citations(result.text, len(hits))
        if invalid:
            logger.warning("Answer cited passages that do not exist: %s", invalid)
        return RAGAnswer(
            question=question,
            answer=result.text,
            mode="llm",
            refused=refused,
            citations=valid,
            invalid_citations=invalid,
            passages=hits,
            retrieval_seconds=retrieval_seconds,
            llm=result,
        )
