"""Request and response bodies. Field limits come from config.yaml (api:)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eip.config import get_config

_API = get_config().api
NarrativeText = Field(min_length=10, max_length=_API.max_narrative_chars)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored


# --- risk ---------------------------------------------------------------------------
class ComplaintIn(Strict):
    narrative: str = NarrativeText
    product: str = Field(min_length=2, max_length=200)
    sub_product: str | None = Field(default=None, max_length=200)
    issue: str | None = Field(default=None, max_length=200)
    sub_issue: str | None = Field(default=None, max_length=200)
    company: str | None = Field(default=None, max_length=200)
    state: str | None = Field(default=None, max_length=10)
    tag_older_american: bool = False
    tag_servicemember: bool = False
    explain: bool = Field(default=True, description="include SHAP reasons (slower)")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "narrative": "I was charged a {$35.00} overdraft fee twice on the same day "
                    "and the bank refuses to refund it.",
                    "product": "Checking or savings account",
                    "issue": "Managing an account",
                    "explain": True,
                }
            ]
        },
    )


class Reason(BaseModel):
    feature: str
    contribution: float
    direction: str


class RiskOut(BaseModel):
    probability: float = Field(description="estimated chance the company gives relief")
    flagged: bool = Field(description="probability >= threshold: route to priority review")
    threshold: float
    model_name: str
    reasons: list[Reason] = []


# --- NLP ----------------------------------------------------------------------------
class NarrativeIn(Strict):
    narrative: str = NarrativeText
    top_k: int = Field(default=3, ge=1, le=10)


class RouteSuggestion(BaseModel):
    product: str
    score: float


class RouteOut(BaseModel):
    suggestions: list[RouteSuggestion]


class EntityOut(BaseModel):
    label: str
    text: str
    canonical: str
    start: int
    end: int


class EntitiesOut(BaseModel):
    text: str = Field(description="the normalized narrative; entity offsets refer to it")
    entities: list[EntityOut]


# --- retrieval and RAG ---------------------------------------------------------------
class QuestionIn(Strict):
    question: str = Field(min_length=3, max_length=_API.max_question_chars)
    k: int | None = Field(default=None, ge=1, le=20, description="passages (search only)")


class Passage(BaseModel):
    n: int
    filename: str
    page: int
    page_label: str
    doc_id: str
    text: str
    similarity: float
    rerank_score: float | None = None


class SearchOut(BaseModel):
    passages: list[Passage]


class Source(BaseModel):
    n: int
    filename: str
    page: int
    page_label: str


class AnswerOut(BaseModel):
    question: str
    answer: str
    mode: Literal["llm", "retrieval_only", "no_passages"]
    refused: bool
    unsupported: bool = Field(description="an answer that cites none of its passages")
    sources: list[Source]
    passages: list[Passage]
    model: str | None = None
    seconds: float


# --- case brief ---------------------------------------------------------------------
class BriefIn(Strict):
    narrative: str = NarrativeText
    product: str | None = Field(default=None, max_length=200)
    issue: str | None = Field(default=None, max_length=200)
    company: str | None = Field(default=None, max_length=200)


class WeakCitation(BaseModel):
    sentence: str
    cites: list[int]
    overlap: float


class BriefOut(BaseModel):
    brief: str
    mode: Literal["llm", "template"]
    product: str
    product_source: Literal["given", "router"]
    routing: list[RouteSuggestion]
    entities: list[dict[str, Any]]
    risk: dict[str, Any] | None
    risk_reasons: list[Reason]
    passages: list[Passage]
    citations: list[int]
    invalid_citations: list[int]
    unverified_numbers: list[str]
    weak_citations: list[WeakCitation]
    rules_uncited: bool = Field(description="rules stated without citing any passage")
    seconds: dict[str, float]


# --- documents ----------------------------------------------------------------------
class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    pages: int


class DocumentsOut(BaseModel):
    documents: list[DocumentInfo]
    total_chunks: int


class IngestOut(BaseModel):
    filename: str
    status: Literal["added", "skipped", "failed"]
    doc_id: str | None = None
    pages: int = 0
    chunks: int = 0
    seconds: float = 0.0
    error: str | None = None


# --- model card ---------------------------------------------------------------------
class RiskModelInfo(BaseModel):
    model_name: str
    threshold: float
    trained_at_utc: str | None
    test_metrics: dict[str, float]


class RouterInfo(BaseModel):
    model_name: str
    trained_at_utc: str | None
    test_macro_f1: float | None
    test_accuracy: float | None


class ModelsOut(BaseModel):
    products: list[str]
    risk_model: RiskModelInfo | None
    router: RouterInfo | None
    llm_model: str | None
    embedding_model: str


# --- service ------------------------------------------------------------------------
class ComponentStatus(BaseModel):
    available: bool
    detail: str


class ReadyOut(BaseModel):
    ready: bool
    components: dict[str, ComponentStatus]


class ErrorOut(BaseModel):
    error: str
    detail: str
    request_id: str | None = None
