"""Padrão Strategy para cálculo de métricas de recomendação @K."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from recommender.evaluation import metrics

MetricFunction = Callable[[list[int], list[int], int], float]


class MetricStrategy(ABC):
    """Interface base para estratégias de métrica @K."""

    @abstractmethod
    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula a métrica para um único usuário.

        Args:
            ground_truth: Itens relevantes do usuário.
            recommended: Itens recomendados ordenados por relevância.
            k: Tamanho da lista de recomendações.

        Returns:
            Valor da métrica.
        """


class PrecisionAtK(MetricStrategy):
    """Estratégia de Precision@K."""

    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula Precision@K."""
        return metrics.precision_at_k(ground_truth, recommended, k)


class RecallAtK(MetricStrategy):
    """Estratégia de Recall@K."""

    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula Recall@K."""
        return metrics.recall_at_k(ground_truth, recommended, k)


class NDCGAtK(MetricStrategy):
    """Estratégia de NDCG@K."""

    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula NDCG@K."""
        return metrics.ndcg_at_k(ground_truth, recommended, k)


class MAPAtK(MetricStrategy):
    """Estratégia de MAP@K."""

    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula MAP@K."""
        return metrics.average_precision_at_k(ground_truth, recommended, k)


class HitRateAtK(MetricStrategy):
    """Estratégia de Hit Rate@K."""

    def compute(self, ground_truth: list[int], recommended: list[int], k: int) -> float:
        """Calcula HitRate@K."""
        return metrics.hit_rate_at_k(ground_truth, recommended, k)


METRIC_REGISTRY: dict[str, type[MetricStrategy]] = {
    "precision": PrecisionAtK,
    "recall": RecallAtK,
    "ndcg": NDCGAtK,
    "map": MAPAtK,
    "hit_rate": HitRateAtK,
}


def get_metric(name: str) -> MetricStrategy:
    """Retorna uma instância da estratégia de métrica solicitada.

    Args:
        name: Nome da métrica.

    Returns:
        Instância de ``MetricStrategy``.
    """
    return METRIC_REGISTRY[name]()
