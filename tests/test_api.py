
import os
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api import app, SearchRequest


def test_search_request_accepts_top_k_boundaries():
    assert SearchRequest(query="policy", top_k=1).top_k == 1
    assert SearchRequest(query="policy", top_k=20).top_k == 20


def test_search_request_rejects_invalid_values():
    with pytest.raises(ValidationError):
        SearchRequest(query="policy", top_k=0)
    with pytest.raises(ValidationError):
        SearchRequest(query="policy", top_k=21)
    with pytest.raises(ValidationError):
        SearchRequest(query="   ")


def test_health_endpoint_is_public():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_documents_endpoint_requires_api_key(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SEARCH_API_KEY", "test-key")
    client = TestClient(app)
    response = client.get("/documents")
    assert response.status_code == 401


def test_upload_rejects_unsupported_file_type(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SEARCH_API_KEY", "test-key")
    client = TestClient(app)
    response = client.post(
        "/documents",
        headers={"X-API-Key": "test-key"},
        files={"file": ("notes.csv", b"a,b\n1,2", "text/csv")}
    )
    assert response.status_code == 415


def test_upload_rejects_empty_file(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SEARCH_API_KEY", "test-key")
    client = TestClient(app)
    response = client.post(
        "/documents",
        headers={"X-API-Key": "test-key"},
        files={"file": ("empty.txt", b"", "text/plain")}
    )
    assert response.status_code == 400
