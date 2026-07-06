"""Testes unitários para a ModelFactory."""

from __future__ import annotations

import pytest

from recommender.models.baseline_models import (
    PopularBaseline,
    RandomBaseline,
    SVDBaseline,
)
from recommender.models.factory import ModelFactory
from recommender.models.neural_recommender import NeuralCollaborativeFiltering


@pytest.mark.unit
class TestModelFactory:
    """Testes para criação de modelos via factory."""

    def test_create_mlp(self) -> None:
        """Deve criar instância de NeuralCollaborativeFiltering."""
        model = ModelFactory.create("mlp", n_users=10, n_items=20)
        assert isinstance(model, NeuralCollaborativeFiltering)

    def test_create_popular(self) -> None:
        """Deve criar instância de PopularBaseline."""
        model = ModelFactory.create("popular")
        assert isinstance(model, PopularBaseline)

    def test_create_random(self) -> None:
        """Deve criar instância de RandomBaseline."""
        model = ModelFactory.create("random")
        assert isinstance(model, RandomBaseline)

    def test_create_svd(self) -> None:
        """Deve criar instância de SVDBaseline."""
        model = ModelFactory.create("svd")
        assert isinstance(model, SVDBaseline)

    def test_create_unknown_model(self) -> None:
        """Deve levantar ValueError para modelo desconhecido."""
        with pytest.raises(ValueError, match="Modelo desconhecido"):
            ModelFactory.create("unknown")
