"""End-to-end API tests exercising the offline (extractive) path.

These run with no API keys set, verifying the service answers with zero
configuration. Provider keys are cleared to guarantee the extractive branch.
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.main import build_app


@pytest.fixture(autouse=True)
def _no_llm_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def client():
    docs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs")
    app = build_app(docs_dir=docs_dir)
    with TestClient(app) as c:
        yield c


def test_health_reports_indexed_chunks(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0
    assert body["llm_enabled"] is False
    assert body["llm_provider"] is None


def test_ask_returns_extractive_answer_with_citations(client):
    resp = client.post("/ask", json={"question": "How does cosine similarity work?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "extractive"
    assert body["model"] is None
    assert body["citations"], "expected at least one citation"
    top = body["citations"][0]
    assert "cosine" in top["text"].lower()
    assert 0.0 < top["score"] <= 1.0
    # The extractive answer echoes the retrieved passage text.
    assert "cosine" in body["answer"].lower()


def test_ask_respects_top_k(client):
    resp = client.post("/ask", json={"question": "TF-IDF keyword documents", "top_k": 2})
    assert resp.status_code == 200
    assert len(resp.json()["citations"]) <= 2


def test_ask_validates_empty_question(client):
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_no_matches_returns_empty_citations(client):
    resp = client.post("/ask", json={"question": "xylophone quibble zephyr"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"] == []
    assert "no relevant passages" in body["answer"].lower()
