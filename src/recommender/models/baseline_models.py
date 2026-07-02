"""Modelos baseline clássicos para recomendação."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from recommender.models.base import BaseRecommender


class PopularBaseline(BaseRecommender):
    """Baseline que recomenda os itens mais populares do treino."""

    def __init__(self) -> None:
        """Inicializa o baseline."""
        self.popular_items: list[int] = []

    def fit(self, train_df: pd.DataFrame) -> None:
        """Ajusta o ranking de popularidade a partir do treino.

        Args:
            train_df: DataFrame com colunas user_id e item_id.
        """
        counts = Counter(train_df["item_id"].tolist())
        self.popular_items = [item for item, _ in counts.most_common()]

    def recommend(
        self, user_id: int, n_items: int, exclude: set[int] | None = None
    ) -> list[int]:
        """Recomenda os itens mais populares excluindo os já vistos.

        Args:
            user_id: ID do usuário (não utilizado no baseline).
            n_items: Número de itens a recomendar.
            exclude: Itens a serem excluídos.

        Returns:
            Lista de item_ids recomendados.
        """
        exclude = exclude or set()
        return [item for item in self.popular_items if item not in exclude][:n_items]


class RandomBaseline(BaseRecommender):
    """Baseline que recomenda itens aleatórios do treino."""

    def __init__(self, seed: int = 42) -> None:
        """Inicializa o baseline com semente fixa.

        Args:
            seed: Semente para reprodutibilidade.
        """
        self.seed = seed
        self.rng = random.Random(seed)
        self.all_items: list[int] = []

    def fit(self, train_df: pd.DataFrame) -> None:
        """Armazena o conjunto de itens do treino.

        Args:
            train_df: DataFrame com coluna item_id.
        """
        self.all_items = sorted(train_df["item_id"].unique().tolist())

    def recommend(
        self, user_id: int, n_items: int, exclude: set[int] | None = None
    ) -> list[int]:
        """Recomenda itens aleatórios excluindo os já vistos.

        Args:
            user_id: ID do usuário (não utilizado no baseline).
            n_items: Número de itens a recomendar.
            exclude: Itens a serem excluídos.

        Returns:
            Lista de item_ids recomendados.
        """
        exclude = exclude or set()
        candidates = [item for item in self.all_items if item not in exclude]
        n = min(n_items, len(candidates))
        return self.rng.sample(candidates, n)


class SVDBaseline(BaseRecommender):
    """Baseline baseado em fatoração SVD da matriz usuário-item."""

    def __init__(self, n_components: int = 50, random_state: int = 42) -> None:
        """Inicializa o baseline SVD.

        Args:
            n_components: Número de componentes latentes.
            random_state: Semente para o TruncatedSVD.
        """
        self.n_components = n_components
        self.random_state = random_state
        self.svd: TruncatedSVD | None = None
        self.user_ids: np.ndarray | None = None
        self.item_ids: np.ndarray | None = None
        self.user2idx: dict[int, int] = {}
        self.item2idx: dict[int, int] = {}
        self.reconstructed: np.ndarray | None = None

    def _build_matrix(self, train_df: pd.DataFrame) -> np.ndarray:
        """Constrói a matriz usuário-item com ratings médios."""
        self.user_ids = np.array(sorted(train_df["user_id"].unique()))
        self.item_ids = np.array(sorted(train_df["item_id"].unique()))
        self.user2idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item2idx = {it: i for i, it in enumerate(self.item_ids)}
        matrix = np.zeros((len(self.user_ids), len(self.item_ids)))
        for row in train_df.itertuples(index=False):
            u_idx = self.user2idx[row.user_id]
            i_idx = self.item2idx[row.item_id]
            matrix[u_idx, i_idx] = row.rating
        return matrix

    def fit(self, train_df: pd.DataFrame) -> None:
        """Ajusta o SVD sobre a matriz usuário-item.

        Args:
            train_df: DataFrame com colunas user_id, item_id e rating.
        """
        matrix = self._build_matrix(train_df)
        self.svd = TruncatedSVD(
            n_components=min(self.n_components, matrix.shape[1] - 1),
            random_state=self.random_state,
        )
        self.reconstructed = self.svd.fit_transform(matrix) @ self.svd.components_

    def recommend(
        self, user_id: int, n_items: int, exclude: set[int] | None = None
    ) -> list[int]:
        """Recomenda itens com maiores scores reconstruídos."""
        exclude = exclude or set()
        if user_id not in self.user2idx or self.reconstructed is None:
            return []
        u_idx = self.user2idx[user_id]
        scores = self.reconstructed[u_idx]
        ranked = sorted(
            zip(self.item_ids, scores, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
        return [int(item) for item, _ in ranked if item not in exclude][:n_items]
