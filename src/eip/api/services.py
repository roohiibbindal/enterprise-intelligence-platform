"""Everything the API serves, loaded once per process on first use.

Models are loaded lazily, so the API starts in seconds and a missing model only disables
the endpoints that need it (they answer 503 with the command that fixes it). One lock per
component stops two simultaneous first requests from loading the same model twice.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eip.config import AppConfig, Settings
from eip.exceptions import EIPError
from eip.genai.case_brief import CaseBriefWriter
from eip.llm.client import ChatClient, make_chat_client
from eip.ml.predict import CHAMPION_FILE, load_bundle, models_dir
from eip.monitoring.prediction_log import PredictionLog
from eip.nlp.classify import ROUTER_FILE, load_router
from eip.nlp.ner import EntityExtractor
from eip.rag.assistant import RAGAssistant
from eip.retrieval.ingest import IngestResult, ingest_file
from eip.retrieval.loaders import SUPPORTED_SUFFIXES, file_id
from eip.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str) -> str:
    """Keep only the base name and safe characters (no paths, no traversal)."""
    base = Path(name.replace("\\", "/")).name
    cleaned = _UNSAFE.sub("_", base).strip("._")
    return cleaned[:120] or "upload"


class Services:
    def __init__(self, cfg: AppConfig, settings: Settings) -> None:
        self.cfg, self.settings = cfg, settings
        self._cache: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()
        self.write_lock = threading.Lock()  # one document upload/delete at a time
        self.prediction_log = PredictionLog(cfg.paths.logs_dir / cfg.api.prediction_log)

    def _get(self, name: str, factory: Callable[[], Any]) -> Any:
        if name in self._cache:
            return self._cache[name]
        with self._registry_lock:
            lock = self._locks.setdefault(name, threading.Lock())
        with lock:
            if name not in self._cache:
                logger.info("Loading %s ...", name)
                self._cache[name] = factory()
        return self._cache[name]

    # --- components -----------------------------------------------------------------
    @property
    def risk_bundle(self) -> dict:
        return self._get("risk model", load_bundle)

    @property
    def router(self) -> dict:
        return self._get("product router", load_router)

    @property
    def extractor(self) -> EntityExtractor:
        return self._get("entity extractor", lambda: EntityExtractor(self.cfg.nlp.spacy_model))

    @property
    def retriever(self) -> Retriever:
        return self._get("retriever", lambda: Retriever.from_config(self.cfg))

    @property
    def llm(self) -> ChatClient | None:
        return self._get("llm client", lambda: make_chat_client(self.settings, self.cfg.llm))

    @property
    def assistant(self) -> RAGAssistant:
        return self._get(
            "rag assistant",
            lambda: RAGAssistant(self.retriever, self.llm, self.cfg.llm.refusal_text),
        )

    @property
    def brief_writer(self) -> CaseBriefWriter:
        def build() -> CaseBriefWriter:
            def optional(getter):
                try:
                    return getter()
                except EIPError as exc:
                    logger.warning("Brief will omit a component: %s", exc)
                    return None

            return CaseBriefWriter(
                self.retriever,
                self.llm,
                optional(lambda: self.risk_bundle),
                optional(lambda: self.router),
                self.extractor,
            )

        return self._get("case brief writer", build)

    # --- documents ------------------------------------------------------------------
    @property
    def uploads_dir(self) -> Path:
        return self.cfg.paths.documents_dir / "uploads"

    def ingest_upload(self, filename: str, content: bytes) -> IngestResult:
        name = safe_filename(filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            return IngestResult(name, "failed", error=f"Unsupported type. Use {SUPPORTED_SUFFIXES}")
        doc_id = file_id(content)
        # uploads/<doc_id>/<original name>: citations show the name the user knows, and two
        # different files with the same name cannot overwrite each other.
        folder = self.uploads_dir / doc_id
        retriever = self.retriever
        with self.write_lock:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / name
            path.write_bytes(content)
            result = ingest_file(path, retriever.store, retriever.embedder, self.cfg)
            if result.status == "failed":
                shutil.rmtree(folder, ignore_errors=True)  # keep only indexed files
        return result

    def delete_document(self, doc_id: str) -> int:
        with self.write_lock:
            removed = self.retriever.store.delete_document(doc_id)
            shutil.rmtree(self.uploads_dir / doc_id, ignore_errors=True)
        return removed

    # --- readiness ------------------------------------------------------------------
    def status(self, check_llm: bool = True) -> dict[str, dict[str, Any]]:
        """What is available, without loading heavy models (files and services only)."""
        models = models_dir(self.cfg)
        out: dict[str, dict[str, Any]] = {}

        def file_status(path: Path, fix: str) -> dict[str, Any]:
            ok = path.is_file()
            return {"available": ok, "detail": "found" if ok else f"missing: run {fix}"}

        out["risk_model"] = file_status(models / CHAMPION_FILE, "python scripts\\train_ml.py")
        out["router"] = file_status(models / ROUTER_FILE, "python scripts\\train_nlp.py")
        try:
            count = self.retriever.store.count()
            out["documents"] = {
                "available": count > 0,
                "detail": f"{count} chunks indexed"
                if count
                else "no documents: run python scripts\\ingest_documents.py or upload one",
            }
        except Exception as exc:  # a broken index should show up here, not crash /ready
            out["documents"] = {"available": False, "detail": f"index error: {exc}"}
        if self.llm is None:
            out["llm"] = {"available": False, "detail": "LLM_PROVIDER=none (passages only)"}
        elif check_llm:
            try:
                self.llm.check()
                out["llm"] = {"available": True, "detail": f"{self.settings.llm_model} ready"}
            except EIPError as exc:
                out["llm"] = {"available": False, "detail": str(exc)}
        else:
            out["llm"] = {"available": True, "detail": f"{self.settings.llm_model} (not checked)"}
        return out
