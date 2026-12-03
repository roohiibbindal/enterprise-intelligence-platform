"""The API with the real trained models (skipped for any model not trained yet)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from eip.api.app import create_app
from eip.api.services import Services
from eip.config import get_config, get_settings
from eip.ml.predict import CHAMPION_FILE, models_dir
from eip.nlp.classify import ROUTER_FILE


@pytest.fixture(scope="module")
def client():
    services = Services(get_config(), get_settings())
    with TestClient(create_app(services)) as c:
        yield c


NARRATIVE = "A debt collector keeps calling me at work about a debt I already paid in full."


@pytest.mark.skipif(not (models_dir() / ROUTER_FILE).is_file(), reason="router not trained")
def test_route_real(client):
    top = client.post("/v1/route", json={"narrative": NARRATIVE}).json()["suggestions"][0]
    assert top["product"] == "Debt collection"


@pytest.mark.skipif(not (models_dir() / CHAMPION_FILE).is_file(), reason="model not trained")
def test_risk_real(client):
    r = client.post("/v1/risk", json={"narrative": NARRATIVE, "product": "Debt collection"})
    body = r.json()
    assert r.status_code == 200 and 0 <= body["probability"] <= 1 and body["reasons"]


def test_ready_real(client):
    body = client.get("/ready", params={"check_llm": False}).json()
    assert {"risk_model", "router", "documents", "llm"} <= set(body["components"])
