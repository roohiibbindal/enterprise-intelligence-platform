"""API tests with fake models and a fake LLM (real FastAPI, real Chroma in a temp folder)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import eip.api.app as api_module
import eip.api.services as services_module
from eip.api.app import create_app
from eip.api.services import Services, safe_filename
from eip.config import Settings, get_config
from eip.exceptions import LLMUnavailableError, ModelNotFoundError
from eip.genai.case_brief import CaseBriefWriter
from eip.llm.client import ChatResult
from eip.ml.predict import RiskPrediction
from eip.nlp.ner import Entity
from eip.retrieval.retriever import Retriever
from eip.retrieval.vector_store import VectorStore
from tests.conftest import FakeEmbedder

NARRATIVE = "I was charged a {$35.00} overdraft fee twice and the bank refuses to refund it."
POLICY = (
    "Northwind Bank card dispute policy. Customers may dispute a card transaction within "
    "ninety days of the statement date by calling card services or using the mobile app."
)


class FakeLLM:
    model = "fake-llm"

    def __init__(self, reply="Within ninety days of the statement date [1].", fail=False):
        self.reply, self.fail = reply, fail

    def check(self):
        if self.fail:
            raise LLMUnavailableError("Cannot reach Ollama")

    def chat(self, messages):
        self.check()
        return ChatResult(self.reply, self.model, 100, 12, 1.5, 1.0)


class FakeExtractor:
    def extract(self, text):
        return [Entity("MONEY", "{$35.00}", "35.00", 17, 25)]


def make_services(tmp_path, api_key="", llm=None):
    base = get_config()
    paths = base.paths.model_copy(
        update={
            "logs_dir": tmp_path / "logs",
            "documents_dir": tmp_path / "docs",
            "artifacts_dir": tmp_path / "artifacts",
            "reports_dir": tmp_path / "reports",
        }
    )
    cfg = base.model_copy(
        update={
            "paths": paths,
            "api": base.api.model_copy(update={"max_upload_mb": 1}),
        }
    )
    svc = Services(cfg, Settings(api_key=api_key, llm_provider="ollama"))
    retriever = Retriever(VectorStore(tmp_path / "chroma", "fake"), FakeEmbedder(), None, 4, 2)
    llm = llm or FakeLLM()
    svc._cache.update(
        {
            "retriever": retriever,
            "llm client": llm,
            "entity extractor": FakeExtractor(),
            "case brief writer": CaseBriefWriter(retriever, llm, None, None, FakeExtractor()),
        }
    )
    return svc


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api_module,
        "predict_one",
        lambda bundle, record: RiskPrediction(0.31, True, 0.22, "fake-model"),
    )
    monkeypatch.setattr(
        api_module,
        "top_contributions",
        lambda b, f, k: [
            {"feature": 'word: "fee" (present)', "contribution": 0.3, "direction": "raises risk"}
        ],
    )
    monkeypatch.setattr(
        api_module,
        "route",
        lambda r, text, top_k: [{"product": "Checking or savings account", "score": 0.8}][:top_k],
    )
    services = make_services(tmp_path)
    services._cache["risk model"] = {"model_name": "fake-model"}
    services._cache["product router"] = {"kind": "fake"}
    return services


@pytest.fixture
def client(svc):
    with TestClient(create_app(svc)) as c:
        yield c


def test_health_and_request_id(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.headers["X-Request-ID"] == "abc123" and "X-Process-Time-Ms" in r.headers


def test_ready_lists_components(client):
    body = client.get("/ready").json()
    assert set(body["components"]) == {"risk_model", "router", "documents", "llm"}
    assert body["components"]["llm"]["available"]
    assert not body["components"]["documents"]["available"]  # empty index
    assert body["ready"] is False


def test_risk_and_prediction_log_without_text(client, svc):
    r = client.post(
        "/v1/risk", json={"narrative": NARRATIVE, "product": "Checking or savings account"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["probability"] == 0.31 and body["flagged"] and body["reasons"][0]["feature"]
    logged = svc.prediction_log.read()
    assert logged[0]["kind"] == "risk" and logged[0]["probability"] == 0.31
    assert NARRATIVE not in json.dumps(logged)  # the narrative itself is never stored


def test_validation_errors_are_readable(client):
    r = client.post("/v1/risk", json={"narrative": "short", "product": "x", "colour": "red"})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "narrative" in detail and "colour" in detail and r.json()["error"] == "ValidationError"


def test_missing_model_is_503_with_fix(tmp_path, monkeypatch):
    def missing():
        raise ModelNotFoundError("No model. Run: python scripts\\train_ml.py")

    monkeypatch.setattr(services_module, "load_bundle", missing)
    with TestClient(create_app(make_services(tmp_path))) as c:
        r = c.post("/v1/risk", json={"narrative": NARRATIVE, "product": "Credit card"})
    assert r.status_code == 503 and "train_ml.py" in r.json()["detail"]


def test_route_and_entities(client):
    r = client.post("/v1/route", json={"narrative": NARRATIVE, "top_k": 1})
    assert r.json()["suggestions"] == [{"product": "Checking or savings account", "score": 0.8}]
    e = client.post("/v1/entities", json={"narrative": NARRATIVE}).json()["entities"]
    assert e[0]["label"] == "MONEY" and e[0]["canonical"] == "35.00"


def test_document_lifecycle_and_ask(client, svc):
    files = {"file": ("card policy.txt", POLICY.encode(), "text/plain")}
    added = client.post("/v1/documents", files=files)
    assert added.status_code == 201 and added.json()["chunks"] == 1
    doc_id = added.json()["doc_id"]
    assert (svc.uploads_dir / doc_id / "card_policy.txt").is_file()
    assert client.post("/v1/documents", files=files).json()["status"] == "skipped"

    listed = client.get("/v1/documents").json()
    assert listed["total_chunks"] == 1 and listed["documents"][0]["filename"] == "card_policy.txt"

    hits = client.post("/v1/search", json={"question": "dispute card transaction"}).json()
    assert hits["passages"][0]["page_label"] == "part 1"

    answer = client.post("/v1/ask", json={"question": "How long to dispute a card charge?"})
    body = answer.json()
    assert answer.status_code == 200 and body["sources"][0]["filename"] == "card_policy.txt"
    assert not body["refused"] and body["model"] == "fake-llm"

    assert client.delete(f"/v1/documents/{doc_id}").json()["chunks_removed"] == 1
    assert not (svc.uploads_dir / doc_id).exists()
    assert client.delete(f"/v1/documents/{doc_id}").status_code == 404
    assert client.delete("/v1/documents/not-an-id").status_code == 422


def test_upload_rejections(client):
    bad_type = client.post("/v1/documents", files={"file": ("x.exe", b"MZ...", "app/x")})
    assert bad_type.status_code == 422 and "Unsupported" in bad_type.json()["error"] + str(
        bad_type.json()
    )
    too_big = client.post(
        "/v1/documents", files={"file": ("big.txt", b"a" * (1024 * 1024 + 1), "text/plain")}
    )
    assert too_big.status_code == 413
    empty = client.post("/v1/documents", files={"file": ("e.txt", b"", "text/plain")})
    assert empty.status_code == 422


def test_ask_when_llm_down_is_503(tmp_path):
    services = make_services(tmp_path, llm=FakeLLM(fail=True))
    with TestClient(create_app(services)) as c:
        c.post("/v1/documents", files={"file": ("p.txt", POLICY.encode(), "text/plain")})
        r = c.post("/v1/ask", json={"question": "How long to dispute?"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_brief(client):
    client.post("/v1/documents", files={"file": ("p.txt", POLICY.encode(), "text/plain")})
    body = client.post("/v1/brief", json={"narrative": NARRATIVE, "product": "Credit card"}).json()
    assert body["mode"] == "llm" and body["product_source"] == "given"
    assert body["citations"] == [1] and body["rules_uncited"] is False


def test_api_key(tmp_path):
    with TestClient(create_app(make_services(tmp_path, api_key="s3cret"))) as c:
        assert c.get("/health").status_code == 200  # liveness needs no key
        assert c.get("/v1/documents").status_code == 401
        assert c.get("/v1/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/v1/documents", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_unknown_url_uses_error_format(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"] == "HTTPException"


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("..\\..\\evil.pdf", "evil.pdf"),
        ("my report (v2).docx", "my_report_v2_.docx"),
        ("/etc/passwd", "passwd"),
        ("...", "upload"),
    ],
)
def test_safe_filename(name, safe):
    assert safe_filename(name) == safe


def test_monitoring_endpoint(client, svc):
    assert client.get("/v1/monitoring").status_code == 404  # no report yet
    out = svc.cfg.paths.reports_dir / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    (out / "monitoring_report.json").write_text(
        json.dumps({"windows": [], "reference_score_bins": None}), encoding="utf-8"
    )
    client.post("/v1/route", json={"narrative": NARRATIVE})
    body = client.get("/v1/monitoring").json()
    assert body["live"]["by_kind"] == {"route": 1}
