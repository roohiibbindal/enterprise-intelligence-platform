"""One real question through retrieval and the configured LLM.

Skipped unless the LLM is reachable with its model pulled and the starter corpus is
indexed (Milestones 7 and 8 setup steps).
"""

from __future__ import annotations

import pytest

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.rag.assistant import RAGAssistant


@pytest.fixture(scope="module")
def assistant():
    cfg, settings = get_config(), get_settings()
    try:
        assistant = RAGAssistant.from_config(cfg, settings)
        if assistant.llm is None:
            pytest.skip("LLM_PROVIDER=none")
        assistant.llm.check()
    except EIPError as exc:
        pytest.skip(f"LLM not available: {exc}")
    indexed = {d["filename"] for d in assistant.retriever.store.list_documents()}
    if not {c.file for c in cfg.rag.starter_corpus} <= indexed:
        pytest.skip("starter corpus not indexed")
    return assistant


def test_answer_cites_the_fdcpa(assistant):
    result = assistant.ask("Between which hours are debt collection calls presumed inconvenient?")
    assert not result.refused and result.citations
    assert any("fdcpa" in h.filename for h in result.cited_passages)


def test_out_of_scope_question_is_refused(assistant):
    assert assistant.ask("What is the current federal funds rate?").refused
