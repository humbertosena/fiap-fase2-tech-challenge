"""Testes unitários para métricas de ranking @K."""

from __future__ import annotations

import pytest

from recommender.evaluation.metrics import (
    average_precision_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


@pytest.mark.unit
class TestPrecisionAtK:
    """Testes para precision_at_k."""

    def test_perfect_recommendation(self) -> None:
        """Precision@3 deve ser 1.0 quando todos os itens são relevantes."""
        ground_truth = [1, 2, 3]
        recommended = [1, 2, 3]
        assert precision_at_k(ground_truth, recommended, 3) == 1.0

    def test_partial_recommendation(self) -> None:
        """Precision@3 deve ser 0.5 para metade de acertos."""
        ground_truth = [1, 2]
        recommended = [1, 5, 6]
        assert precision_at_k(ground_truth, recommended, 3) == pytest.approx(1 / 3)

    def test_empty_recommendation(self) -> None:
        """Precision@K deve ser 0.0 para lista vazia."""
        assert precision_at_k([1, 2], [], 3) == 0.0


@pytest.mark.unit
class TestRecallAtK:
    """Testes para recall_at_k."""

    def test_full_recall(self) -> None:
        """Recall@3 deve ser 1.0 quando todos os relevantes estão presentes."""
        ground_truth = [1, 2]
        recommended = [1, 2, 3]
        assert recall_at_k(ground_truth, recommended, 3) == 1.0

    def test_partial_recall(self) -> None:
        """Recall@3 deve ser 0.5 para metade dos relevantes recuperados."""
        ground_truth = [1, 2, 3, 4]
        recommended = [1, 5, 6]
        assert recall_at_k(ground_truth, recommended, 3) == 0.25

    def test_empty_ground_truth(self) -> None:
        """Recall@K deve ser 0.0 quando não há ground truth."""
        assert recall_at_k([], [1, 2, 3], 3) == 0.0


@pytest.mark.unit
class TestNdcgAtK:
    """Testes para ndcg_at_k."""

    def test_perfect_ndcg(self) -> None:
        """NDCG@3 deve ser 1.0 para ordenação perfeita."""
        ground_truth = [1, 2, 3]
        recommended = [1, 2, 3]
        assert ndcg_at_k(ground_truth, recommended, 3) == 1.0

    def test_zero_ndcg(self) -> None:
        """NDCG@3 deve ser 0.0 sem acertos."""
        ground_truth = [1, 2, 3]
        recommended = [4, 5, 6]
        assert ndcg_at_k(ground_truth, recommended, 3) == 0.0

    def test_empty_inputs(self) -> None:
        """NDCG@K deve ser 0.0 para entradas vazias."""
        assert ndcg_at_k([], [1, 2], 2) == 0.0
        assert ndcg_at_k([1, 2], [], 2) == 0.0


@pytest.mark.unit
class TestAveragePrecisionAtK:
    """Testes para average_precision_at_k."""

    def test_ap_perfect(self) -> None:
        """AP@3 deve ser 1.0 para recomendação perfeita."""
        ground_truth = [1, 2, 3]
        recommended = [1, 2, 3]
        assert average_precision_at_k(ground_truth, recommended, 3) == 1.0

    def test_ap_partial(self) -> None:
        """AP@3 deve refletir acertos nas primeiras posições."""
        ground_truth = [1, 2, 3]
        recommended = [1, 5, 2]
        ap = (1 / 1 + 2 / 3) / 3
        assert average_precision_at_k(ground_truth, recommended, 3) == pytest.approx(ap)


@pytest.mark.unit
class TestHitRateAtK:
    """Testes para hit_rate_at_k."""

    def test_hit(self) -> None:
        """Hit Rate@3 deve ser 1.0 com pelo menos um acerto."""
        ground_truth = [1, 2]
        recommended = [5, 1, 6]
        assert hit_rate_at_k(ground_truth, recommended, 3) == 1.0

    def test_miss(self) -> None:
        """Hit Rate@3 deve ser 0.0 sem acertos."""
        ground_truth = [1, 2]
        recommended = [3, 4, 5]
        assert hit_rate_at_k(ground_truth, recommended, 3) == 0.0
