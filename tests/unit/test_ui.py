"""UI: helper functions, the API client, and the Streamlit app with a fake API."""

from __future__ import annotations

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from eip.config import PROJECT_ROOT
from eip.ui.client import APIClient, APIError
from eip.ui.components import brief_checks, highlight_entities, reasons_chart

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


# --- helpers --------------------------------------------------------------------------
def test_highlight_escapes_html_and_marks_entities():
    text = "Paid {$35.00} to <script>Bank</script> under Reg E"
    entities = [
        {"label": "MONEY", "text": "{$35.00}", "start": 5, "end": 13},
        {"label": "REGULATION", "text": "Reg E", "start": 45, "end": 50},
        {"label": "ORG", "text": "wrong offsets", "start": 0, "end": 4},  # ignored
    ]
    out = highlight_entities(text, entities)
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert out.count("<mark") == 2 and ">MONEY</sup>" in out


def test_reasons_chart_spec():
    spec = reasons_chart(
        [
            {"feature": "fee", "contribution": 0.3, "direction": "raises risk"},
            {"feature": "issue", "contribution": -0.5, "direction": "lowers risk"},
        ]
    ).to_dict()
    assert spec["encoding"]["color"]["scale"]["range"] == ["#ec4647", "#257de0"]
    assert spec["encoding"]["y"]["sort"] == ["issue", "fee"]  # strongest first


def test_brief_checks_messages():
    msgs = brief_checks(
        {
            "rules_uncited": True,
            "unverified_numbers": ["900"],
            "weak_citations": [{"cites": [2], "overlap": 0.1, "sentence": "X"}],
            "invalid_citations": [5],
        }
    )
    assert len(msgs) == 4 and "900" in msgs[2]


# --- client ---------------------------------------------------------------------------
def make_client(handler) -> APIClient:
    return APIClient("http://api:8000", api_key="k", transport=httpx.MockTransport(handler))


def test_client_sends_key_and_parses_errors():
    def handler(request):
        assert request.headers["X-API-Key"] == "k"
        return httpx.Response(
            503, json={"error": "ModelNotFoundError", "detail": "Run: python scripts\\train_ml.py"}
        )

    with pytest.raises(APIError, match="train_ml.py") as exc:
        make_client(handler).risk({"narrative": "x" * 20, "product": "Credit card"})
    assert exc.value.status == 503


def test_client_explains_api_down():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(APIError, match="run_api.py"):
        make_client(handler).health()


def test_upload_failure_is_a_result_not_an_exception():
    def handler(request):
        return httpx.Response(
            422, json={"filename": "x.exe", "status": "failed", "error": "Unsupported type"}
        )

    result = make_client(handler).upload("x.exe", b"MZ")
    assert result["status"] == "failed" and "Unsupported" in result["error"]


# --- the app, end to end with a fake API ----------------------------------------------
class FakeAPI:
    base_url = "http://fake"

    def __init__(self, down=False):
        self.down = down

    def _up(self):
        if self.down:
            raise APIError("Cannot reach the API at http://fake. Start it: run_api.py")

    def health(self):
        self._up()
        return {"status": "ok", "version": "test"}

    def models(self):
        self._up()
        return {
            "products": ["Credit card", "Debt collection"],
            "risk_model": None,
            "router": None,
            "llm_model": "fake",
            "embedding_model": "e",
        }

    def route(self, narrative, top_k=3):
        return {"suggestions": [{"product": "Credit card", "score": 0.9}]}

    def entities(self, narrative):
        return {
            "text": narrative,
            "entities": [
                {
                    "label": "MONEY",
                    "text": "{$450.00}",
                    "canonical": "450.00",
                    "start": narrative.index("{"),
                    "end": narrative.index("}") + 1,
                }
            ],
        }

    def risk(self, record, explain=True):
        self.risk_record = record
        return {
            "probability": 0.42,
            "flagged": True,
            "threshold": 0.22,
            "model_name": "m",
            "reasons": [{"feature": "fee", "contribution": 0.3, "direction": "raises risk"}],
        }


class FakeAPIWithBrief(FakeAPI):
    def brief(self, narrative, product=None, issue=None, company=None):
        self.brief_product = product
        return {
            "brief": "Summary: x.\nRelevant rules: A rule.\nNext steps: y.",
            "mode": "llm",
            "passages": [],
            "rules_uncited": True,
            "weak_citations": [],
            "unverified_numbers": [],
            "invalid_citations": [],
        }


def run_app(api) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["api_client"] = api
    return at.run()


def test_triage_page_scores_with_routed_product():
    api = FakeAPI()
    at = run_app(api)
    assert not at.exception
    assert at.title[0].value == "Complaint triage"
    at.text_area(key="narrative").set_value(
        "I disputed a {$450.00} charge on my credit card and the bank ignored it."
    ).run()
    next(b for b in at.button if b.label == "Analyse").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Relief probability"] == "42%" and metrics["Queue"] == "Priority review"
    assert metrics["Product"] == "Credit card"
    assert api.risk_record["product"] == "Credit card"  # router's choice was used for risk


def test_app_shows_clear_error_when_api_is_down():
    at = run_app(FakeAPI(down=True))
    assert not at.exception
    assert any("run_api.py" in e.value for e in at.error)


def test_brief_shows_checks_and_lets_router_choose_product():
    api = FakeAPIWithBrief()
    at = run_app(api)
    at.text_area(key="narrative").set_value(
        "I disputed a {$450.00} charge on my credit card and the bank ignored it."
    ).run()
    next(b for b in at.button if b.label == "Analyse").click().run()
    next(b for b in at.button if b.label == "Write case brief").click().run()
    assert not at.exception
    assert any("cites no passage" in w.value for w in at.warning)
    assert api.brief_product is None  # router decided, so the brief re-routes itself
