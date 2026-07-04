"""Padrão Factory para criação de modelos de recomendação."""

from __future__ import annotations

from typing import Any

from recommender.models.base import BaseRecommender
from recommender.models.baseline_models import (
    PopularBaseline,
    RandomBaseline,
    SVDBaseline,
)
from recommender.models.neural_recommender import NeuralCollaborativeFiltering

RecommenderModel = BaseRecommender | NeuralCollaborativeFiltering
"""União dos tipos de modelo que a factory pode instanciar."""

_REGISTRY: dict[str, type[BaseRecommender] | type[NeuralCollaborativeFiltering]] = {
    "mlp": NeuralCollaborativeFiltering,
    "popular": PopularBaseline,
    "random": RandomBaseline,
    "svd": SVDBaseline,
}


class ModelFactory:
    """Factory que centraliza a criação de instâncias de modelos."""

    @staticmethod
    def create(model_name: str, **kwargs: Any) -> RecommenderModel:
        """Cria uma instância do modelo registrado.

        Args:
            model_name: Nome do modelo em ``_REGISTRY``.
            **kwargs: Argumentos repassados ao construtor do modelo.

        Returns:
            Instância do modelo solicitado.

        Raises:
            ValueError: Se o nome não estiver registrado.
        """
        if model_name not in _REGISTRY:
            raise ValueError(f"Modelo desconhecido: {model_name}")
        return _REGISTRY[model_name](**kwargs)
