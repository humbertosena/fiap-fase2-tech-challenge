"""Testes de smoke para a API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from recommender.api.main import app


@pytest.mark.smoke
def test_api_starts() -> None:
    """Verifica se a aplicação FastAPI inicia corretamente."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.smoke
def test_openapi_schema_available() -> None:
    """Verifica se o schema OpenAPI está acessível."""
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "paths" in response.json()
