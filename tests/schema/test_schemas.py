"""Testes de validação dos schemas Pydantic da API."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from recommender.schemas.recommendation import (
    ErrorResponse,
    HealthResponse,
    ItemScore,
    RecommendationRequest,
    RecommendationResponse,
)


@pytest.mark.schema
class TestItemScore:
    """Testes para ItemScore."""

    def test_valid_item_score(self) -> None:
        """Deve aceitar item_id e score válidos."""
        score = ItemScore(item_id=42, score=3.5)
        assert score.item_id == 42
        assert score.score == pytest.approx(3.5)

    def test_invalid_item_id(self) -> None:
        """Deve rejeitar item_id menor que 1."""
        with pytest.raises(ValidationError):
            ItemScore(item_id=0, score=1.0)


@pytest.mark.schema
class TestRecommendationRequest:
    """Testes para RecommendationRequest."""

    def test_default_values(self) -> None:
        """Deve aplicar valores padrão corretamente."""
        request = RecommendationRequest(user_id=1)
        assert request.top_k == 10
        assert request.exclude_seen is True

    def test_top_k_within_range(self) -> None:
        """Deve aceitar top_k dentro do intervalo [1, 100]."""
        request = RecommendationRequest(user_id=1, top_k=50)
        assert request.top_k == 50

    def test_top_k_too_low(self) -> None:
        """Deve rejeitar top_k menor que 1."""
        with pytest.raises(ValidationError):
            RecommendationRequest(user_id=1, top_k=0)

    def test_top_k_too_high(self) -> None:
        """Deve rejeitar top_k maior que 100."""
        with pytest.raises(ValidationError):
            RecommendationRequest(user_id=1, top_k=101)


@pytest.mark.schema
class TestRecommendationResponse:
    """Testes para RecommendationResponse."""

    def test_valid_response(self) -> None:
        """Deve construir resposta com recomendações."""
        response = RecommendationResponse(
            user_id=1,
            recommendations=[ItemScore(item_id=10, score=5.0)],
            model_version="1",
            model_name="svd",
        )
        assert response.user_id == 1
        assert len(response.recommendations) == 1


@pytest.mark.schema
class TestHealthResponse:
    """Testes para HealthResponse."""

    def test_valid_health(self) -> None:
        """Deve construir health response."""
        response = HealthResponse(status="ok", timestamp="2026-07-11T00:00:00")
        assert response.status == "ok"


@pytest.mark.schema
class TestErrorResponse:
    """Testes para ErrorResponse."""

    def test_valid_error(self) -> None:
        """Deve construir error response."""
        response = ErrorResponse(detail="Erro de exemplo")
        assert response.detail == "Erro de exemplo"
