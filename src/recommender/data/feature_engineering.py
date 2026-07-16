"""Engenharia de features e split treino/teste para o pipeline DVC."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd

from recommender.utils.config import settings
from recommender.utils.experiment_config import load_experiment_config
from recommender.utils.logging_config import get_logger
from recommender.utils.mlflow_utils import configure_mlflow
from recommender.utils.seeds import set_seeds

logger = get_logger(__name__)


def load_interactions(path: Path) -> pd.DataFrame:
    """Carrega o CSV de interações brutas.

    Args:
        path: Caminho do CSV de interações.

    Returns:
        DataFrame com as interações.
    """
    return pd.read_csv(path)


def filter_cold_start(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    """Remove usuários e itens com menos interações que o mínimo.

    Args:
        df: DataFrame de interações.
        min_interactions: Número mínimo de interações por usuário/item.

    Returns:
        DataFrame filtrado.
    """
    while True:
        user_counts = df["user_id"].value_counts()
        item_counts = df["item_id"].value_counts()
        valid_users = set(user_counts[user_counts >= min_interactions].index)
        valid_items = set(item_counts[item_counts >= min_interactions].index)
        filtered = df[df["user_id"].isin(valid_users) & df["item_id"].isin(valid_items)]
        if len(filtered) == len(df):
            return filtered
        df = filtered


def build_index_maps(df: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """Cria mapeamentos user_id -> idx e item_id -> idx.

    Args:
        df: DataFrame filtrado.

    Returns:
        Tupla com dicionários user2idx e item2idx.
    """
    user2idx = {int(u): i for i, u in enumerate(sorted(df["user_id"].unique()))}
    item2idx = {int(it): i for i, it in enumerate(sorted(df["item_id"].unique()))}
    return user2idx, item2idx


def apply_index_maps(
    df: pd.DataFrame, user2idx: dict[int, int], item2idx: dict[int, int]
) -> pd.DataFrame:
    """Adiciona colunas de índice ao DataFrame.

    Args:
        df: DataFrame de interações.
        user2idx: Mapeamento de usuário.
        item2idx: Mapeamento de item.

    Returns:
        DataFrame enriquecido com user_idx e item_idx.
    """
    df = df.copy()
    df["user_idx"] = df["user_id"].map(user2idx)
    df["item_idx"] = df["item_id"].map(item2idx)
    return df


def _split_single_user(
    group: pd.DataFrame, train_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide as interações de um único usuário em treino e teste."""
    group = group.sort_values("timestamp").reset_index(drop=True)
    n_train = max(1, int(len(group) * train_fraction))
    return group.iloc[:n_train], group.iloc[n_train:]


def split_by_user(
    df: pd.DataFrame, train_fraction: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide os dados por usuário em treino e teste."""
    train_parts, test_parts = [], []
    for _user_id, group in df.groupby("user_id"):
        train_part, test_part = _split_single_user(group, train_fraction)
        train_parts.append(train_part)
        test_parts.append(test_part)
    return pd.concat(train_parts, ignore_index=True), pd.concat(
        test_parts, ignore_index=True
    )


def _save_json_map(path: Path, mapping: dict[int, int]) -> None:
    """Salva um dicionário de mapeamento em JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f)


def save_outputs(
    df: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    user2idx: dict[int, int],
    item2idx: dict[int, int],
    processed_path: Path,
) -> None:
    """Persiste os dados processados e mapeamentos."""
    processed_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path / "interactions.csv", index=False)
    train.to_csv(processed_path / "interactions_train.csv", index=False)
    test.to_csv(processed_path / "interactions_test.csv", index=False)
    _save_json_map(processed_path / "user2idx.json", user2idx)
    _save_json_map(processed_path / "item2idx.json", item2idx)
    logger.info("Dados processados salvos em %s", processed_path)


def _build_processed_data(
    raw_path: Path, processed_path: Path, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int], dict[int, int]]:
    """Carrega, filtra, indexa e divide as interações."""
    min_interactions = config["mlp"]["min_interactions"]
    train_fraction = config["mlp"]["train_test_fraction"]

    df = load_interactions(raw_path / "interactions.csv")
    filtered = filter_cold_start(df, min_interactions)
    user2idx, item2idx = build_index_maps(filtered)
    indexed = apply_index_maps(filtered, user2idx, item2idx)
    train, test = split_by_user(indexed, train_fraction, settings.random_seed)
    save_outputs(indexed, train, test, user2idx, item2idx, processed_path)
    return train, test, user2idx, item2idx


def _log_feature_eng_params(
    config: dict,
    user2idx: dict[int, int],
    item2idx: dict[int, int],
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Loga parâmetros e métricas do stage no MLflow."""
    with mlflow.start_run(run_name="feature_engineering"):
        mlflow.log_param("min_interactions", config["mlp"]["min_interactions"])
        mlflow.log_param("train_fraction", config["mlp"]["train_test_fraction"])
        mlflow.log_param("n_users", len(user2idx))
        mlflow.log_param("n_items", len(item2idx))
        mlflow.log_param("train_size", len(train))
        mlflow.log_param("test_size", len(test))


def main() -> None:
    """Executa o stage de engenharia de features."""
    set_seeds()
    configure_mlflow()

    config = load_experiment_config()
    raw_path = Path(settings.data_raw_path)
    processed_path = Path(settings.data_processed_path)

    train, test, user2idx, item2idx = _build_processed_data(
        raw_path, processed_path, config
    )
    _log_feature_eng_params(config, user2idx, item2idx, train, test)


if __name__ == "__main__":
    main()
