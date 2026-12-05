"""API tests: skipped automatically if fastapi / httpx are not installed."""
import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv("CHURN_ARTIFACTS_DIR", str(trained_dir))
    from src.serving import app as app_module

    importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    body = r.json()
    assert r.status_code == 200 and 0 <= body["churn_score"] <= 1
    assert body["clientnum"] == "A1" and body["fallback_used"] is False


def test_predict_rejects_malformed(client, valid_payload):
    assert client.post("/predict", json={**valid_payload, "customer_age": -5}).status_code == 422
    assert client.post("/predict", json={"customer_age": 40}).status_code == 422
    assert client.post("/predict", content="not json").status_code == 422


def test_predict_unseen_category_warns(client, valid_payload):
    r = client.post("/predict", json={**valid_payload, "card_category": "Diamond"})
    assert r.status_code == 200 and "unseen_category:card_category" in r.json()["warnings"]


def test_predict_batch_and_metrics(client, valid_payload):
    r = client.post("/predict_batch", json={"records": [valid_payload, valid_payload]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.get("/metrics").json()["requests"] >= 1
