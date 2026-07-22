"""Wrapper PyFunc para registrar baselines no MLflow Model Registry."""

from __future__ import annotations

import pickle
from typing import Any

import mlflow.pyfunc
import pandas as pd


class BaselinePyFunc(mlflow.pyfunc.PythonModel):
    """Wrapper MLflow pyfunc para modelos baseline."""

    def load_context(self, context: Any) -> None:
        """Carrega o baseline a partir do artefato do MLflow.

        Args:
            context: Contexto do MLflow com artifacts.
        """
        with open(context.artifacts["baseline"], "rb") as f:
            self.baseline = pickle.load(f)

    def predict(self, context: Any, model_input: pd.DataFrame) -> list[list[int]]:
        """Gera recomendações para os usuários do input.

        Args:
            context: Contexto do MLflow.
            model_input: DataFrame com colunas user_id e n_items.

        Returns:
            Lista de listas de item_ids recomendados.
        """
        results = []
        for row in model_input.itertuples(index=False):
            user_id = int(row.user_id)
            n_items = int(row.n_items)
            recs = self.baseline.recommend(user_id, n_items)
            results.append(recs)
        return results
