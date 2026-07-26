"""Serviço de inferência para a API de recomendação."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd

from recommender.schemas.recommendation import ItemScore, RecommendationResponse
from recommender.utils.config import settings
from recommender.utils.logging_config import get_logger

logger = get_logger(__name__)

MODEL_NAME = "fiap-fase2-recommender"
_PRODUCTION_MODEL: Any | None = None


def _now_iso() -> str:
    """Retorna timestamp UTC no formato ISO."""
    return datetime.now(timezone.utc).isoformat()


def _load_production_version() -> dict[str, Any]:
    """Carrega metadados da versão de produção.

    Returns:
        Dicionário com run_id, version e model_name.

    Raises:
        RuntimeError: Se o arquivo de versão não for encontrado.
    """
    version_file = Path(settings.models_path) / "production_version.txt"
    if not version_file.exists():
        raise RuntimeError("Arquivo production_version.txt não encontrado")
    with open(version_file, encoding="utf-8") as f:
        return json.load(f)


def load_production_model() -> Any:
    """Carrega o modelo de produção do MLflow Model Registry.

    Returns:
        Modelo pyfunc carregado.

    Raises:
        RuntimeError: Se o modelo não puder ser carregado.
    """
    global _PRODUCTION_MODEL  # noqa: PLW0603
    if _PRODUCTION_MODEL is not None:
        return _PRODUCTION_MODEL

    try:
        model_uri = f"models:/{MODEL_NAME}@production"
        logger.info("Carregando modelo de produção: %s", model_uri)
        _PRODUCTION_MODEL = mlflow.pyfunc.load_model(model_uri)
    except Exception as exc:  # noqa: BLE001
        logger.error("Falha ao carregar modelo do MLflow: %s", exc)
        raise RuntimeError(
            f"Não foi possível carregar o modelo de produção: {exc}"
        ) from exc

    return _PRODUCTION_MODEL


def _load_seen_items(user_id: int) -> set[int]:
    """Carrega itens já vistos pelo usuário no treino.

    Args:
        user_id: ID do usuário.

    Returns:
        Conjunto de item_ids vistos.
    """
    train_path = Path(settings.data_processed_path) / "interactions_train.csv"
    if not train_path.exists():
        return set()
    train = pd.read_csv(train_path)
    user_train = train[train["user_id"] == user_id]
    return set(user_train["item_id"].tolist())


def _score_items(item_ids: list[int]) -> list[ItemScore]:
    """Associa scores decrescentes a uma lista ordenada de itens.

    Args:
        item_ids: Lista de item_ids ordenada por relevância.

    Returns:
        Lista de ItemScore com scores baseados no ranking.
    """
    return [
        ItemScore(item_id=int(item), score=float(len(item_ids) - idx))
        for idx, item in enumerate(item_ids)
    ]


def get_recommendations(
    user_id: int, top_k: int = 10, exclude_seen: bool = True
) -> RecommendationResponse:
    """Gera recomendações para um usuário.

    Args:
        user_id: ID do usuário.
        top_k: Número de recomendações desejadas.
        exclude_seen: Se deve excluir itens já vistos.

    Returns:
        Resposta com recomendações e metadados do modelo.
    """
    model = load_production_model()
    version_info = _load_production_version()

    seen: set[int] = set()
    if exclude_seen:
        seen = _load_seen_items(user_id)

    # Pede mais itens para compensar exclusões e garantir top_k.
    request_k = top_k + len(seen) if exclude_seen else top_k
    request_k = max(request_k, top_k)

    input_df = pd.DataFrame({"user_id": [user_id], "n_items": [request_k]})
    predictions = model.predict(input_df)
    item_ids = predictions[0] if predictions else []

    if exclude_seen:
        item_ids = [item for item in item_ids if item not in seen]

    recommendations = _score_items(item_ids[:top_k])

    return RecommendationResponse(
        user_id=user_id,
        recommendations=recommendations,
        model_version=str(version_info.get("version", "unknown")),
        model_name=str(version_info.get("model_name", MODEL_NAME)),
    )
