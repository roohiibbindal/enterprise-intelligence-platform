"""FastAPI application: every model in the project behind one local HTTP API.

Run with ``python scripts\\run_api.py``; interactive docs at http://127.0.0.1:8000/docs.
Endpoints are plain ``def`` functions: FastAPI runs them in a worker thread pool, so a
slow LLM call does not block /health or other requests.
"""

from __future__ import annotations

import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from eip import __version__
from eip.api.schemas import (
    AnswerOut,
    BriefIn,
    BriefOut,
    ComplaintIn,
    DocumentsOut,
    EntitiesOut,
    ErrorOut,
    IngestOut,
    ModelsOut,
    NarrativeIn,
    Passage,
    QuestionIn,
    ReadyOut,
    RiskOut,
    RouteOut,
    SearchOut,
)
from eip.api.services import Services
from eip.config import get_config, get_settings
from eip.exceptions import (
    DataValidationError,
    DocumentProcessingError,
    EIPError,
    LLMUnavailableError,
    ModelNotFoundError,
)
from eip.ml.explain import top_contributions
from eip.ml.predict import predict_one, prepare_records
from eip.monitoring.live import summarize_log
from eip.monitoring.prediction_log import text_fingerprint
from eip.nlp.classify import route
from eip.nlp.preprocess import normalize_text
from eip.retrieval.vector_store import Hit

logger = logging.getLogger("eip.api")

# Our errors -> HTTP status. 503 = a dependency is missing (model not trained, LLM down).
_STATUS = {
    ModelNotFoundError: status.HTTP_503_SERVICE_UNAVAILABLE,
    LLMUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
    DataValidationError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    DocumentProcessingError: status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def passages(hits: list[Hit]) -> list[Passage]:
    return [
        Passage(
            n=i,
            filename=h.filename,
            page=h.page,
            page_label=h.page_label,
            doc_id=h.doc_id,
            text=h.text,
            similarity=h.score,
            rerank_score=h.rerank_score,
        )
        for i, h in enumerate(hits, 1)
    ]


def get_services(request: Request) -> Services:
    return request.app.state.services


Svc = Annotated[Services, Depends(get_services)]


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass their own ``Services`` (with fakes) instead of the real one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            app.state.services = Services(get_config(), get_settings())
        logger.info("API ready (models load on first use)")
        yield

    app = FastAPI(
        title="Enterprise Intelligence Platform API",
        version=__version__,
        description="Complaint relief-risk scoring, product routing, entity extraction, "
        "cited answers from your documents and case briefs. Runs locally.",
        lifespan=lifespan,
    )
    if services is not None:
        app.state.services = services

    def require_key(request: Request) -> None:
        expected = request.app.state.services.settings.api_key.get_secret_value()
        given = request.headers.get("X-API-Key", "")
        if expected and not secrets.compare_digest(given.encode(), expected.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong X-API-Key")

    # --- request id, timing and errors ------------------------------------------------
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Process-Time-Ms"] = f"{ms:.0f}"
        logger.info(
            "%s %s -> %d in %.0f ms [%s]",
            request.method,
            request.url.path,
            response.status_code,
            ms,
            request.state.request_id,
        )
        return response

    def error(request: Request, code: int, kind: str, detail: str) -> JSONResponse:
        body = ErrorOut(
            error=kind, detail=detail, request_id=getattr(request.state, "request_id", None)
        )
        return JSONResponse(body.model_dump(), status_code=code)

    @app.exception_handler(EIPError)
    async def eip_error(request: Request, exc: EIPError):
        code = next((c for t, c in _STATUS.items() if isinstance(exc, t)), 500)
        if code == 500:
            logger.exception("Unhandled project error", exc_info=exc)
        return error(request, code, type(exc).__name__, str(exc))

    @app.exception_handler(StarletteHTTPException)  # also covers 404 for unknown URLs
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error(request, exc.status_code, "HTTPException", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        detail = "; ".join(
            f"{'.'.join(str(x) for x in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
        )
        return error(request, status.HTTP_422_UNPROCESSABLE_CONTENT, "ValidationError", detail)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        logger.exception("Unexpected error [%s]", getattr(request.state, "request_id", "-"))
        return error(request, 500, "InternalError", "Unexpected error; see logs/api.log")

    # --- service ----------------------------------------------------------------------
    @app.get("/health", tags=["service"])
    def health() -> dict:
        """Liveness: the process is up. Loads nothing."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", response_model=ReadyOut, tags=["service"])
    def ready(svc: Svc, check_llm: bool = True) -> ReadyOut:
        """Which components can serve requests, and how to fix the ones that cannot."""
        components = svc.status(check_llm=check_llm)
        return ReadyOut(
            ready=all(c["available"] for c in components.values()), components=components
        )

    v1 = dict(dependencies=[Depends(require_key)])

    @app.get("/v1/models", response_model=ModelsOut, tags=["service"], **v1)
    def models(svc: Svc) -> ModelsOut:
        """Product list and model card: what is deployed and how it scored on the test set."""

        def optional(getter):
            try:
                return getter()
            except EIPError:
                return None

        bundle, router = optional(lambda: svc.risk_bundle), optional(lambda: svc.router)
        risk = router_info = None
        if bundle:
            risk = {
                "model_name": bundle["model_name"],
                "threshold": round(float(bundle["threshold"]), 4),
                "trained_at_utc": bundle.get("trained_at_utc"),
                "test_metrics": {
                    k: round(float(v), 4) for k, v in bundle.get("test_metrics", {}).items()
                },
            }
        if router:
            test = router.get("test", {})
            router_info = {
                "model_name": router.get("model_name", router.get("kind", "router")),
                "trained_at_utc": router.get("trained_at_utc"),
                "test_macro_f1": test.get("macro_f1"),
                "test_accuracy": test.get("accuracy"),
            }
        return ModelsOut(
            products=[str(c) for c in router["classes"]] if router else [],
            risk_model=risk,
            router=router_info,
            llm_model=None if svc.settings.llm_provider == "none" else svc.settings.llm_model,
            embedding_model=svc.cfg.rag.embedding_model,
        )

    @app.get("/v1/monitoring", tags=["service"], **v1)
    def monitoring(svc: Svc) -> dict:
        """Latest monitoring report (python scripts\\monitor.py) plus live traffic now."""
        path = svc.cfg.paths.reports_dir / "monitoring" / "monitoring_report.json"
        if not path.is_file():
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                "No monitoring report yet. Run: python scripts\\monitor.py",
            )
        report = json.loads(path.read_text(encoding="utf-8"))
        report["live"] = summarize_log(
            svc.prediction_log.read(), report.get("reference_score_bins"), svc.cfg.monitoring
        )
        return report

    # --- risk -------------------------------------------------------------------------
    @app.post("/v1/risk", response_model=RiskOut, tags=["models"], **v1)
    def predict_risk(body: ComplaintIn, svc: Svc) -> RiskOut:
        """Chance the company gives relief, the review flag and (optionally) SHAP reasons."""
        record = body.model_dump(exclude={"explain"})
        bundle = svc.risk_bundle
        result = predict_one(bundle, record)
        reasons = top_contributions(bundle, prepare_records([record]), 6) if body.explain else []
        svc.prediction_log.write(
            "risk",
            {
                "narrative_sha": text_fingerprint(body.narrative),
                "narrative_chars": len(body.narrative),
                "product": body.product,
                "issue": body.issue,
                "company": body.company,
                "probability": result.probability,
                "flagged": result.flagged,
                "threshold": result.threshold,
                "model": result.model_name,
            },
        )
        return RiskOut(**asdict(result), reasons=reasons)

    # --- NLP --------------------------------------------------------------------------
    @app.post("/v1/route", response_model=RouteOut, tags=["models"], **v1)
    def route_product(body: NarrativeIn, svc: Svc) -> RouteOut:
        """Which product team should handle the complaint, best first."""
        suggestions = route(svc.router, body.narrative, top_k=body.top_k)
        svc.prediction_log.write(
            "route",
            {
                "narrative_sha": text_fingerprint(body.narrative),
                "narrative_chars": len(body.narrative),
                "top": suggestions[0]["product"],
                "score": suggestions[0]["score"],
            },
        )
        return RouteOut(suggestions=suggestions)

    @app.post("/v1/entities", response_model=EntitiesOut, tags=["models"], **v1)
    def entities(body: NarrativeIn, svc: Svc) -> EntitiesOut:
        """Amounts, laws and regulations, account types and organizations in the text."""
        found = svc.extractor.extract(body.narrative)
        return EntitiesOut(
            text=normalize_text(body.narrative), entities=[e.as_dict() for e in found]
        )

    # --- documents and RAG ------------------------------------------------------------
    @app.post("/v1/search", response_model=SearchOut, tags=["documents"], **v1)
    def search(body: QuestionIn, svc: Svc) -> SearchOut:
        """Most relevant passages from the indexed documents (no LLM)."""
        return SearchOut(passages=passages(svc.retriever.retrieve(body.question, k=body.k)))

    @app.post("/v1/ask", response_model=AnswerOut, tags=["documents"], **v1)
    def ask(body: QuestionIn, svc: Svc) -> AnswerOut:
        """Answer from the documents with numbered citations, or say they do not answer."""
        start = time.perf_counter()
        result = svc.assistant.ask(body.question)
        sources = result.as_dict()["sources"]
        svc.prediction_log.write(
            "ask",
            {
                "question_chars": len(body.question),
                "mode": result.mode,
                "refused": result.refused,
                "unsupported": result.unsupported,
                "citations": len(result.citations),
                "top_rerank": result.passages[0].rerank_score if result.passages else None,
                "llm_seconds": result.llm.seconds if result.llm else None,
            },
        )
        return AnswerOut(
            question=result.question,
            answer=result.answer,
            mode=result.mode,
            refused=result.refused,
            unsupported=result.unsupported,
            sources=sources,
            passages=passages(result.passages),
            model=result.llm.model if result.llm else None,
            seconds=round(time.perf_counter() - start, 2),
        )

    @app.post("/v1/brief", response_model=BriefOut, tags=["documents"], **v1)
    def brief(body: BriefIn, svc: Svc) -> BriefOut:
        """Case brief: routing, entities, relief risk and rules, written up by the LLM."""
        result = svc.brief_writer.write(body.narrative, body.product, body.issue, body.company)
        data = result.as_dict()
        data["passages"] = passages(result.passages)
        data["entities"] = [{k: e[k] for k in ("label", "text")} for e in result.entities]
        for key in ("narrative", "llm"):
            data.pop(key)
        svc.prediction_log.write(
            "brief",
            {
                "narrative_sha": text_fingerprint(body.narrative),
                "mode": result.mode,
                "product": result.product,
                "product_source": result.product_source,
                "probability": result.risk["probability"] if result.risk else None,
                "citations": len(result.citations),
                "weak_citations": len(result.weak_citations),
                "unverified_numbers": len(result.unverified_numbers),
                "rules_uncited": result.rules_uncited,
            },
        )
        return BriefOut(**data)

    @app.get("/v1/documents", response_model=DocumentsOut, tags=["documents"], **v1)
    def list_documents(svc: Svc) -> DocumentsOut:
        store = svc.retriever.store
        return DocumentsOut(documents=store.list_documents(), total_chunks=store.count())

    @app.post("/v1/documents", response_model=IngestOut, tags=["documents"], **v1)
    def upload_document(file: Annotated[UploadFile, File()], svc: Svc) -> JSONResponse:
        """Upload a PDF, DOCX or TXT file and index it. The same file twice is skipped."""
        limit = svc.cfg.api.max_upload_mb * 1024 * 1024
        content = file.file.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"File is larger than {svc.cfg.api.max_upload_mb} MB",
            )
        if not content:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The file is empty")
        result = svc.ingest_upload(file.filename or "upload", content)
        code = {"added": 201, "skipped": 200, "failed": 422}[result.status]
        return JSONResponse(IngestOut(**asdict(result)).model_dump(), status_code=code)

    @app.delete("/v1/documents/{doc_id}", tags=["documents"], **v1)
    def delete_document(doc_id: str, svc: Svc) -> dict:
        if not (len(doc_id) == 16 and all(c in "0123456789abcdef" for c in doc_id)):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "doc_id is 16 hex characters"
            )
        removed = svc.delete_document(doc_id)
        if not removed:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No document {doc_id}")
        return {"doc_id": doc_id, "chunks_removed": removed}

    return app


app = create_app()
