"""Interface comum dos modelos de recomendação baseados em interações."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseRecommender(ABC):
    """Contrato comum para modelos de recomendação treinados em interações."""

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        """Ajusta o modelo a partir do DataFrame de interações de treino.

        Args:
            train_df: DataFrame com colunas user_id, item_id e rating.
        """

    @abstractmethod
    def recommend(
        self, user_id: int, n_items: int, exclude: set[int] | None = None
    ) -> list[int]:
        """Retorna os top-N itens recomendados para o usuário.

        Args:
            user_id: ID do usuário.
            n_items: Número de itens a recomendar.
            exclude: Itens a serem excluídos do ranking.

        Returns:
            Lista de item_ids ordenada por relevância decrescente.
        """
