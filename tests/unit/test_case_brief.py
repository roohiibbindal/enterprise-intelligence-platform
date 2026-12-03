"""Case-brief assembly and checks, with fake components (no models or LLM)."""

from __future__ import annotations

from eip.genai.case_brief import CaseBriefWriter, retrieval_query, unverified_numbers
from eip.llm.client import ChatResult
from eip.nlp.ner import Entity
from eip.retrieval.vector_store import Hit

PASSAGE = Hit(
    "c",
    "A consumer must report a billing error within 60 days.",
    "tila.pdf",
    170,
    "p. 170",
    "d",
    0.7,
    3.0,
)
NARRATIVE = "I was charged {$450.00} twice on my credit card and the bank ignored my dispute."


class FakeExtractor:
    def extract(self, text):
        return [
            Entity("MONEY", "{$450.00}", "450.00", 0, 9),
            Entity("REGULATION", "Fair Credit Billing Act", "FCBA", 0, 1),
        ]


class FakeRetriever:
    def __init__(self):
        self.query = None

    def retrieve(self, query):
        self.query = query
        return [PASSAGE]


class FakeLLM:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.messages = reply, None

    def chat(self, messages):
        self.messages = messages
        return ChatResult(self.reply, "fake", 500, 80, 4.0, 2.0)


def writer(llm=None):
    return CaseBriefWriter(FakeRetriever(), llm, None, None, FakeExtractor())


def test_unverified_numbers_ignores_citations_and_known_values():
    brief = "Charged $450 twice [1]; report within 60 days [1]. Refund 900 by 2025."
    assert unverified_numbers(brief, ["{$450.00}", "within 60 days"]) == ["900", "2025"]
    assert unverified_numbers("Paid $1,250.00 and 0.50", ["1250 and 0.5"]) == []
    steps = "Next steps:\n1. Call the bank.\n2) Refund $75.\n3. Close."
    assert unverified_numbers(steps, ["no numbers"]) == ["75"]


def test_retrieval_query_has_product_laws_and_narrative_start():
    q = retrieval_query(
        "Credit card",
        "Billing dispute",
        [{"label": "REGULATION", "canonical": "FCBA"}],
        "word " * 200,
    )
    assert q.startswith("Credit card Billing dispute FCBA word")
    assert len(q.split()) == 5 + 60


def test_template_brief_without_llm():
    brief = writer().write(NARRATIVE, product="Credit card")
    assert brief.mode == "template" and brief.product_source == "given"
    assert "[1] tila.pdf, p. 170" in brief.brief and brief.risk is None


def test_llm_brief_checks_citations_and_numbers():
    llm = FakeLLM(
        "Summary: double charge of $450.\nKey facts: $450.\n"
        "Relevant rules: report within 60 days [1] and [3].\n"
        "Next steps: refund $900 within 5 days."
    )
    w = writer(llm)
    brief = w.write(NARRATIVE, product="Credit card", issue="Billing dispute")
    assert brief.mode == "llm" and brief.citations == [1] and brief.invalid_citations == [3]
    assert brief.unverified_numbers == ["5", "900"]  # 450 and 60 come from the inputs
    user = llm.messages[1]["content"]
    assert "<narrative>" in user and "Entities found: MONEY {$450.00}" in user
    assert "FCBA" in w.retriever.query


def test_unknown_product_without_router():
    brief = writer().write(NARRATIVE)
    assert brief.product == "unknown" and brief.routing == []


def test_long_narrative_is_clipped_in_prompt():
    from eip.genai.case_brief import clip_words

    assert clip_words("a b c", 5) == "a b c"
    assert clip_words("w " * 10, 3) == "w w w [... narrative truncated]"


def test_weak_citation_detects_sentence_not_from_passage():
    from eip.genai.case_brief import weak_citations

    good = "A consumer must report a billing error within 60 days [1]."
    bad = "Reinvestigation procedures require furnishing documentation describing verification [1]."
    assert weak_citations(good, [PASSAGE]) == []
    flagged = weak_citations(f"{good} {bad}", [PASSAGE])
    assert len(flagged) == 1 and flagged[0]["cites"] == [1] and flagged[0]["overlap"] < 0.5


def test_rules_without_citation():
    from eip.genai.case_brief import rules_without_citation

    assert rules_without_citation("Relevant rules: TILA tolerance is $5.\nNext steps: call.")
    assert not rules_without_citation("Relevant rules: report in 60 days [1].\nNext steps: x")
    assert not rules_without_citation("Relevant rules: No retrieved passage applies.\nNext: x")
    assert not rules_without_citation("Summary only.")
