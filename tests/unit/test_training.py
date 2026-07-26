"""Testes unitários do treinamento: early stopping e negative sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from recommender.models.neural_recommender import (
    EarlyStopping,
    NeuralCollaborativeFiltering,
)
from recommender.training.train import build_positive_pairs, sample_negatives


@pytest.mark.unit
class TestEarlyStopping:
    """Testes para o EarlyStopping com rastreio de melhora."""

    def test_stops_after_patience(self) -> None:
        """Deve parar após ``patience`` épocas sem melhora."""
        early_stopping = EarlyStopping(patience=2)
        assert early_stopping(1.0) is False
        assert early_stopping(1.5) is False
        assert early_stopping(1.4) is True

    def test_improved_flag_tracks_best_epoch(self) -> None:
        """``improved`` deve sinalizar apenas épocas com nova melhor loss."""
        early_stopping = EarlyStopping(patience=3)
        early_stopping(1.0)
        assert early_stopping.improved is True
        early_stopping(2.0)
        assert early_stopping.improved is False
        early_stopping(0.5)
        assert early_stopping.improved is True

    def test_min_delta_ignores_marginal_gains(self) -> None:
        """Melhoras menores que ``min_delta`` não zeram o contador."""
        early_stopping = EarlyStopping(patience=1, min_delta=0.1)
        early_stopping(1.0)
        assert early_stopping(0.95) is True
        assert early_stopping.improved is False


@pytest.mark.unit
class TestSampleNegatives:
    """Testes para a amostragem de negativos."""

    def test_excludes_seen_items(self) -> None:
        """Negativos não podem conter itens já vistos pelo usuário."""
        pos_users = np.array([0, 0, 1], dtype=np.int64)
        seen = {0: {0, 1, 2}, 1: {3}}
        rng = np.random.default_rng(42)
        neg_users, neg_items = sample_negatives(pos_users, seen, 10, 4, rng)
        assert len(neg_users) == len(pos_users) * 4
        for user, item in zip(neg_users, neg_items, strict=True):
            assert int(item) not in seen[int(user)]

    def test_deterministic_with_seed(self) -> None:
        """A mesma seed deve produzir os mesmos negativos."""
        pos_users = np.array([0, 1, 2], dtype=np.int64)
        seen: dict[int, set[int]] = {}
        first = sample_negatives(pos_users, seen, 100, 2, np.random.default_rng(7))
        second = sample_negatives(pos_users, seen, 100, 2, np.random.default_rng(7))
        assert np.array_equal(first[1], second[1])


@pytest.mark.unit
class TestBuildPositivePairs:
    """Testes para a extração de pares positivos."""

    def test_filters_by_relevance_threshold(self) -> None:
        """Apenas interações com rating >= threshold viram positivos."""
        import pandas as pd

        df = pd.DataFrame(
            {
                "user_idx": [0, 0, 1],
                "item_idx": [10, 11, 12],
                "rating": [5.0, 2.0, 4.0],
            }
        )
        users, items = build_positive_pairs(df, 4.0)
        assert users.tolist() == [0, 1]
        assert items.tolist() == [10, 12]


@pytest.mark.unit
def test_forward_handles_batch_of_one() -> None:
    """O forward deve retornar tensor 1-D mesmo para batch unitário."""
    model = NeuralCollaborativeFiltering(n_users=5, n_items=5, embedding_dim=4)
    output = model(torch.tensor([1]), torch.tensor([2]))
    assert output.shape == (1,)
