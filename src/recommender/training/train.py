"""Treinamento do MLP com feedback implícito e baselines para o pipeline DVC.

O MLP é treinado como um ranker implícito: interações com rating acima do
``relevance_threshold`` viram exemplos positivos e, para cada positivo, são
amostrados ``negative_samples`` itens não vistos pelo usuário. A loss é
``BCEWithLogitsLoss``, alinhando o objetivo de treino à avaliação por
métricas de ranking (@K) do stage evaluate.
"""

from __future__ import annotations

import copy
import json
import pickle
import shutil
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from recommender.data.feature_engineering import split_by_user
from recommender.models.base import BaseRecommender
from recommender.models.baseline_models import (
    PopularBaseline,
    RandomBaseline,
    SVDBaseline,
)
from recommender.models.factory import ModelFactory
from recommender.models.neural_recommender import (
    EarlyStopping,
    NeuralCollaborativeFiltering,
)
from recommender.models.pyfunc_wrapper import BaselinePyFunc
from recommender.utils.config import settings
from recommender.utils.experiment_config import load_experiment_config
from recommender.utils.logging_config import get_logger
from recommender.utils.mlflow_utils import configure_mlflow
from recommender.utils.seeds import set_seeds

logger = get_logger(__name__)


class TrainingData(NamedTuple):
    """Dados preparados para o treinamento do MLP.

    Attributes:
        train_split: Interações de treino (após separar a validação).
        user2idx: Mapeamento global user_id -> índice denso.
        item2idx: Mapeamento global item_id -> índice denso.
        seen: Conjunto de item_idx já vistos por user_idx no treino completo.
        train_positives: Pares (user_idx, item_idx) positivos de treino.
        val_loader: DataLoader fixo de validação (positivos + negativos).
    """

    train_split: pd.DataFrame
    user2idx: dict[int, int]
    item2idx: dict[int, int]
    seen: dict[int, set[int]]
    train_positives: tuple[np.ndarray, np.ndarray]
    val_loader: DataLoader


def load_processed_data(processed_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os conjuntos de treino e teste processados.

    Args:
        processed_path: Diretório dos dados processados.

    Returns:
        Tupla com DataFrames de treino e teste.
    """
    train = pd.read_csv(processed_path / "interactions_train.csv")
    test = pd.read_csv(processed_path / "interactions_test.csv")
    return train, test


def load_index_maps(processed_path: Path) -> tuple[dict[int, int], dict[int, int]]:
    """Carrega os mapeamentos globais gerados no stage feature_eng.

    Args:
        processed_path: Diretório dos dados processados.

    Returns:
        Tupla com dicionários user2idx e item2idx.
    """
    with open(processed_path / "user2idx.json", encoding="utf-8") as f:
        user2idx = {int(user): idx for user, idx in json.load(f).items()}
    with open(processed_path / "item2idx.json", encoding="utf-8") as f:
        item2idx = {int(item): idx for item, idx in json.load(f).items()}
    return user2idx, item2idx


def build_positive_pairs(
    df: pd.DataFrame, relevance_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai pares (user_idx, item_idx) tratados como feedback positivo.

    Args:
        df: DataFrame com colunas user_idx, item_idx e rating.
        relevance_threshold: Rating mínimo para considerar a interação positiva.

    Returns:
        Tupla com arrays de índices de usuários e itens.
    """
    positives = df[df["rating"] >= relevance_threshold]
    users = positives["user_idx"].to_numpy(dtype=np.int64)
    items = positives["item_idx"].to_numpy(dtype=np.int64)
    return users, items


def build_seen_items(df: pd.DataFrame) -> dict[int, set[int]]:
    """Mapeia user_idx -> conjunto de item_idx vistos (qualquer rating).

    Args:
        df: DataFrame de interações de treino completo.

    Returns:
        Dicionário usado para evitar amostrar falsos negativos.
    """
    return df.groupby("user_idx")["item_idx"].apply(set).to_dict()


def sample_negatives(
    pos_users: np.ndarray,
    seen: dict[int, set[int]],
    n_items: int,
    n_negatives: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Amostra itens não vistos como exemplos negativos.

    Para cada interação positiva são sorteados ``n_negatives`` itens
    uniformemente, reamostrando quando o item sorteado já foi visto
    pelo usuário.

    Args:
        pos_users: Índices dos usuários das interações positivas.
        seen: Conjunto de itens vistos por usuário.
        n_items: Total de itens no catálogo.
        n_negatives: Negativos por interação positiva.
        rng: Gerador de números aleatórios com seed fixa.

    Returns:
        Tupla (user_idx, item_idx) dos exemplos negativos.
    """
    neg_users = np.repeat(pos_users, n_negatives)
    neg_items = rng.integers(0, n_items, size=len(neg_users))
    for i, user in enumerate(neg_users):
        user_seen = seen.get(int(user), set())
        while int(neg_items[i]) in user_seen:
            neg_items[i] = rng.integers(0, n_items)
    return neg_users, neg_items


def build_interaction_loader(
    pos_users: np.ndarray,
    pos_items: np.ndarray,
    seen: dict[int, set[int]],
    n_items: int,
    mlp_config: dict,
    rng: np.random.Generator,
    shuffle: bool,
) -> DataLoader:
    """Monta um DataLoader com positivos e negativos amostrados.

    Args:
        pos_users: Índices de usuários das interações positivas.
        pos_items: Índices de itens das interações positivas.
        seen: Conjunto de itens vistos por usuário.
        n_items: Total de itens no catálogo.
        mlp_config: Hiperparâmetros do MLP.
        rng: Gerador de números aleatórios.
        shuffle: Se o DataLoader deve embaralhar os exemplos.

    Returns:
        DataLoader com tensores (users, items, labels).
    """
    neg_users, neg_items = sample_negatives(
        pos_users, seen, n_items, mlp_config["negative_samples"], rng
    )
    users = torch.from_numpy(np.concatenate([pos_users, neg_users]))
    items = torch.from_numpy(np.concatenate([pos_items, neg_items]))
    labels = torch.cat([torch.ones(len(pos_users)), torch.zeros(len(neg_users))])
    dataset = TensorDataset(users, items, labels)
    return DataLoader(dataset, batch_size=mlp_config["batch_size"], shuffle=shuffle)


def _run_batch(
    model: NeuralCollaborativeFiltering,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Executa um batch de treino (com optimizer) ou de avaliação."""
    users, items, labels = (tensor.to(device) for tensor in batch)
    if optimizer is not None:
        optimizer.zero_grad()
    loss = criterion(model(users, items), labels)
    if optimizer is not None:
        loss.backward()
        optimizer.step()
    return loss.item() * len(labels)


def train_epoch(
    model: NeuralCollaborativeFiltering,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Executa uma época de treinamento."""
    model.train()
    total = sum(
        _run_batch(model, batch, criterion, device, optimizer) for batch in loader
    )
    return total / len(loader.dataset)


def evaluate_loss(
    model: NeuralCollaborativeFiltering,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Calcula a loss média em um DataLoader."""
    model.eval()
    with torch.no_grad():
        total = sum(_run_batch(model, batch, criterion, device) for batch in loader)
    return total / len(loader.dataset)


def train_mlp(
    model: NeuralCollaborativeFiltering,
    data: TrainingData,
    mlp_config: dict,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Treina o MLP com BCE + negative sampling e early stopping.

    Os negativos de treino são reamostrados a cada época; ao final, o
    checkpoint com menor valid loss é restaurado no modelo.

    Args:
        model: Modelo MLP.
        data: Dados preparados para o treinamento.
        mlp_config: Hiperparâmetros do MLP.
        device: Dispositivo de execução.
        rng: Gerador de números aleatórios.

    Returns:
        Histórico de loss de treino e validação.
    """
    pos_users, pos_items = data.train_positives
    n_items = len(data.item2idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=mlp_config["lr"])
    criterion = nn.BCEWithLogitsLoss()
    early_stopping = EarlyStopping(patience=mlp_config["early_stopping_patience"])
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(mlp_config["epochs"]):
        loader = build_interaction_loader(
            pos_users, pos_items, data.seen, n_items, mlp_config, rng, shuffle=True
        )
        train_loss = train_epoch(model, loader, optimizer, criterion, device)
        val_loss = evaluate_loss(model, data.val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
        logger.info(
            "Epoch %s - train_loss: %.4f - val_loss: %.4f",
            epoch + 1,
            train_loss,
            val_loss,
        )
        should_stop = early_stopping(val_loss)
        if early_stopping.improved:
            best_state = copy.deepcopy(model.state_dict())
        if should_stop:
            logger.info("Early stopping na época %s", epoch + 1)
            break

    model.load_state_dict(best_state)
    return history


def train_baselines(train_df: pd.DataFrame, seed: int) -> dict[str, BaseRecommender]:
    """Treina os modelos baseline.

    Args:
        train_df: DataFrame de treino.
        seed: Semente para reprodutibilidade.

    Returns:
        Dicionário com baselines treinados.
    """
    baselines: dict[str, BaseRecommender] = {
        "popular": PopularBaseline(),
        "random": RandomBaseline(seed=seed),
        "svd": SVDBaseline(random_state=seed),
    }
    for baseline in baselines.values():
        baseline.fit(train_df)
    return baselines


def save_artifacts(
    model: NeuralCollaborativeFiltering,
    user2idx: dict[int, int],
    item2idx: dict[int, int],
    baselines: dict[str, BaseRecommender],
    mlp_config: dict,
    models_path: Path,
) -> None:
    """Persiste modelo, encoders e baselines.

    Args:
        model: Modelo MLP treinado.
        user2idx: Mapeamento de usuários.
        item2idx: Mapeamento de itens.
        baselines: Dicionário de baselines treinados.
        mlp_config: Hiperparâmetros do MLP.
        models_path: Diretório de destino.
    """
    models_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models_path / "model.pt")
    encoder = {
        "user2idx": user2idx,
        "item2idx": item2idx,
        "mlp_config": mlp_config,
    }
    with open(models_path / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    with open(models_path / "baselines.pkl", "wb") as f:
        pickle.dump(baselines, f)
    logger.info("Modelo, encoders e baselines salvos em %s", models_path)


def save_mlflow_models(
    model: NeuralCollaborativeFiltering,
    baselines: dict[str, BaseRecommender],
    models_path: Path,
) -> dict[str, Path]:
    """Salva modelos no formato MLflow localmente.

    Args:
        model: Modelo MLP treinado.
        baselines: Dicionário de baselines treinados.
        models_path: Diretório de destino.

    Returns:
        Dicionário nome -> diretório do modelo MLflow.
    """
    mlflow_models_path = models_path / "mlflow_models"
    if mlflow_models_path.exists():
        shutil.rmtree(mlflow_models_path)
    mlflow_models_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    mlp_dir = mlflow_models_path / "model"
    mlflow.pytorch.save_model(model, path=str(mlp_dir), serialization_format="pickle")
    paths["mlp"] = mlp_dir

    for name, baseline in baselines.items():
        baseline_path = mlflow_models_path / f"baseline_{name}.pkl"
        with open(baseline_path, "wb") as f:
            pickle.dump(baseline, f)
        baseline_dir = mlflow_models_path / f"baseline_{name}"
        mlflow.pyfunc.save_model(
            path=str(baseline_dir),
            python_model=BaselinePyFunc(),
            artifacts={"baseline": str(baseline_path)},
        )
        paths[name] = baseline_dir
    return paths


def log_mlflow_models(paths: dict[str, Path]) -> None:
    """Envia modelos MLflow salvos localmente para o tracking.

    Args:
        paths: Dicionário nome -> diretório do modelo MLflow.
    """
    for name, model_dir in paths.items():
        mlflow.log_artifacts(str(model_dir), artifact_path=name)
        logger.info("Modelo %s logado no MLflow", name)


def build_training_data(
    processed_path: Path, mlp_config: dict, rng: np.random.Generator
) -> TrainingData:
    """Prepara positivos de treino/validação e estruturas auxiliares.

    Args:
        processed_path: Diretório dos dados processados.
        mlp_config: Hiperparâmetros do MLP.
        rng: Gerador de números aleatórios.

    Returns:
        TrainingData com tudo que o treinamento consome.
    """
    train_df, _ = load_processed_data(processed_path)
    user2idx, item2idx = load_index_maps(processed_path)
    seen = build_seen_items(train_df)
    train_split, val_split = split_by_user(train_df, 0.9, settings.random_seed)
    threshold = mlp_config["relevance_threshold"]
    train_positives = build_positive_pairs(train_split, threshold)
    val_users, val_items = build_positive_pairs(val_split, threshold)
    val_loader = build_interaction_loader(
        val_users, val_items, seen, len(item2idx), mlp_config, rng, shuffle=False
    )
    return TrainingData(
        train_split, user2idx, item2idx, seen, train_positives, val_loader
    )


def log_run_params(mlp_config: dict, device: torch.device, data: TrainingData) -> None:
    """Loga hiperparâmetros e dimensões do dataset no MLflow."""
    mlflow.log_params(mlp_config)
    mlflow.log_params(
        {
            "device": str(device),
            "loss": "bce_with_logits_negative_sampling",
            "n_users": len(data.user2idx),
            "n_items": len(data.item2idx),
            "n_train_positives": len(data.train_positives[0]),
        }
    )


def persist_and_log(
    model: NeuralCollaborativeFiltering,
    data: TrainingData,
    baselines: dict[str, BaseRecommender],
    mlp_config: dict,
    models_path: Path,
    history: dict[str, list[float]],
) -> None:
    """Persiste artefatos locais e publica modelos e métricas no MLflow."""
    save_artifacts(
        model, data.user2idx, data.item2idx, baselines, mlp_config, models_path
    )
    mlflow_model_paths = save_mlflow_models(model, baselines, models_path)
    log_mlflow_models(mlflow_model_paths)
    mlflow.log_artifact(str(models_path / "model.pt"))
    mlflow.log_artifact(str(models_path / "encoder.pkl"))
    mlflow.log_artifact(str(models_path / "baselines.pkl"))
    mlflow.log_metric("final_train_loss", history["train_loss"][-1])
    mlflow.log_metric("best_val_loss", min(history["val_loss"]))


def main() -> None:
    """Executa o stage de treinamento."""
    set_seeds()
    configure_mlflow()

    config = load_experiment_config()
    mlp_config = config["mlp"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(settings.random_seed)

    processed_path = Path(settings.data_processed_path)
    models_path = Path(settings.models_path)

    data = build_training_data(processed_path, mlp_config, rng)
    model: NeuralCollaborativeFiltering = ModelFactory.create(
        "mlp",
        n_users=len(data.user2idx),
        n_items=len(data.item2idx),
        embedding_dim=mlp_config["embedding_dim"],
        hidden_dims=mlp_config["hidden_dims"],
        dropout=mlp_config["dropout"],
    )
    model = model.to(device)
    baselines = train_baselines(data.train_split, settings.random_seed)

    with mlflow.start_run(run_name="train"):
        log_run_params(mlp_config, device, data)
        history = train_mlp(model, data, mlp_config, device, rng)
        persist_and_log(model, data, baselines, mlp_config, models_path, history)


if __name__ == "__main__":
    main()
