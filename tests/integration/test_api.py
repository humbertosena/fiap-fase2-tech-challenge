"""Testes de integração da API FastAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from recommender.api import main as api_main
from recommender.api import recommendation_service as service_module
from recommender.utils.config import settings


class FakeModel:
    """Modelo fake para mockar inferência do MLflow."""

    def __init__(self, items: list[int]) -> None:
        """Inicializa com uma lista fixa de itens."""
        self.items = items

    def predict(self, model_input: Any) -> list[list[int]]:
        """Retorna os mesmos itens independentemente do input."""
        return [self.items]


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """Substitui o modelo de produção por um fake."""
    model = FakeModel([10, 20, 30, 40, 50])
    monkeypatch.setattr(service_module, "_PRODUCTION_MODEL", model)
    return model


@pytest.fixture
def ensure_production_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Garante a existência do arquivo production_version.txt."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    version_file = models_dir / "production_version.txt"
    version_file.write_text(
        json.dumps(
            {
                "run_id": "fake-run-id",
                "version": 1,
                "model_name": "fiap-fase2-recommender",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "models_path", str(models_dir))
    return version_file


@pytest.fixture
def ensure_processed_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Cria dados processados mínimos para testes de recomendação."""
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    train_file = processed_dir / "interactions_train.csv"
    train_file.write_text("user_id,item_id,rating\n1,99,5\n", encoding="utf-8")
    monkeypatch.setattr(settings, "data_processed_path", str(processed_dir))
    return processed_dir


@pytest.fixture
def client(
    fake_model: FakeModel,
    ensure_production_version: Path,
    ensure_processed_data: Path,
) -> TestClient:
    """Retorna TestClient com dependências mockadas."""
    return TestClient(api_main.app)


@pytest.mark.integration
class TestHealthEndpoint:
    """Testes para o endpoint /health."""

    def test_health_returns_ok(self, client: TestClient) -> None:
        """Deve retornar status ok e timestamp."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "timestamp" in data


@pytest.mark.integration
class TestReadyEndpoint:
    """Testes para o endpoint /ready."""

    def test_ready_returns_ok(self, client: TestClient) -> None:
        """Deve retornar 200 quando modelo está disponível."""
        response = client.get("/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"


@pytest.mark.integration
class TestRecommendEndpoint:
    """Testes para o endpoint /recommend."""

    def test_recommend_returns_items(self, client: TestClient) -> None:
        """Deve retornar recomendações no formato esperado."""
        payload = {"user_id": 1, "top_k": 3, "exclude_seen": False}
        response = client.post("/recommend", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["user_id"] == 1
        assert len(data["recommendations"]) == 3
        assert data["model_version"] == "1"
        assert data["model_name"] == "fiap-fase2-recommender"

    def test_recommend_excludes_seen(self, client: TestClient) -> None:
        """Deve excluir itens já vistos quando exclude_seen=True."""
        payload = {"user_id": 1, "top_k": 5, "exclude_seen": True}
        response = client.post("/recommend", json=payload)
        assert response.status_code == 200
        item_ids = [r["item_id"] for r in response.json()["recommendations"]]
        assert 99 not in item_ids

    def test_recommend_invalid_top_k(self, client: TestClient) -> None:
        """Deve retornar 422 para top_k inválido."""
        response = client.post("/recommend", json={"user_id": 1, "top_k": 0})
        assert response.status_code == 422

    def test_recommend_missing_user_id(self, client: TestClient) -> None:
        """Deve retornar 422 quando user_id está ausente."""
        response = client.post("/recommend", json={"top_k": 5})
        assert response.status_code == 422
