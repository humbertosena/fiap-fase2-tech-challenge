"""Avaliação dos modelos com métricas @K no conjunto de teste."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from recommender.evaluation.strategy import get_metric
from recommender.models.neural_recommender import NeuralCollaborativeFiltering
from recommender.utils.config import settings
from recommender.utils.experiment_config import load_experiment_config
from recommender.utils.logging_config import get_logger
from recommender.utils.mlflow_utils import configure_mlflow
from recommender.utils.seeds import set_seeds

logger = get_logger(__name__)


def load_data(processed_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega conjuntos de treino e teste processados.

    Args:
        processed_path: Diretório dos dados processados.

    Returns:
        Tupla com DataFrames de treino e teste.
    """
    train = pd.read_csv(processed_path / "interactions_train.csv")
    test = pd.read_csv(processed_path / "interactions_test.csv")
    return train, test


def load_artifacts(
    models_path: Path,
) -> tuple[NeuralCollaborativeFiltering, dict, dict]:
    """Carrega modelo MLP, encoders e baselines.

    Args:
        models_path: Diretório dos artefatos.

    Returns:
        Tupla com modelo, encoders e baselines.
    """
    with open(models_path / "encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    with open(models_path / "baselines.pkl", "rb") as f:
        baselines = pickle.load(f)
    user2idx = encoder["user2idx"]
    item2idx = encoder["item2idx"]
    mlp_config = encoder.get("mlp_config", {})
    model = NeuralCollaborativeFiltering(
        n_users=len(user2idx),
        n_items=len(item2idx),
        embedding_dim=mlp_config.get("embedding_dim", 32),
        hidden_dims=mlp_config.get("hidden_dims", [128, 64, 32]),
        dropout=mlp_config.get("dropout", 0.2),
    )
    model.load_state_dict(torch.load(models_path / "model.pt", weights_only=True))
    model.eval()
    return model, encoder, baselines


def build_ground_truth(
    test: pd.DataFrame, relevance_threshold: float
) -> dict[int, set[int]]:
    """Constrói o conjunto de itens relevantes por usuário.

    Args:
        test: DataFrame de teste.
        relevance_threshold: Rating mínimo para considerar relevante.

    Returns:
        Dicionário user_id -> set de item_ids relevantes.
    """
    relevant = test[test["rating"] >= relevance_threshold]
    return relevant.groupby("user_id")["item_id"].apply(set).to_dict()


def build_seen_items(train: pd.DataFrame) -> dict[int, set[int]]:
    """Constrói o conjunto de itens já vistos por usuário no treino.

    Args:
        train: DataFrame de treino.

    Returns:
        Dicionário user_id -> set de item_ids vistos.
    """
    return train.groupby("user_id")["item_id"].apply(set).to_dict()


def recommend_mlp(
    model: NeuralCollaborativeFiltering,
    user_id: int,
    user2idx: dict[int, int],
    item2idx: dict[int, int],
    seen: set[int],
    k: int,
    device: torch.device,
) -> list[int]:
    """Gera recomendações top-K com o MLP.

    Args:
        model: Modelo MLP treinado.
        user_id: ID do usuário.
        user2idx: Mapeamento user_id -> idx.
        item2idx: Mapeamento item_id -> idx.
        seen: Itens já vistos pelo usuário.
        k: Tamanho da lista de recomendações.
        device: Dispositivo de execução.

    Returns:
        Lista de item_ids recomendados.
    """
    if user_id not in user2idx:
        return []
    user_idx = user2idx[user_id]
    all_items = list(item2idx.keys())
    item_indices = [item2idx[it] for it in all_items]
    user_tensor = torch.full(
        (len(all_items),), user_idx, dtype=torch.long, device=device
    )
    item_tensor = torch.tensor(item_indices, dtype=torch.long, device=device)
    with torch.no_grad():
        scores = model(user_tensor, item_tensor).cpu().numpy()
    candidates = [
        (it, score)
        for it, score in zip(all_items, scores, strict=True)
        if it not in seen
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [it for it, _ in candidates[:k]]


def recommend_baseline(
    baseline: object,
    user_id: int,
    seen: set[int],
    k: int,
) -> list[int]:
    """Gera recomendações top-K com um baseline.

    Args:
        baseline: Instância de baseline.
        user_id: ID do usuário.
        seen: Itens já vistos pelo usuário.
        k: Tamanho da lista de recomendações.

    Returns:
        Lista de item_ids recomendados.
    """
    return baseline.recommend(user_id, k, exclude=seen)


def evaluate_model(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    ks: list[int],
) -> dict[str, float]:
    """Calcula métricas @K para um modelo.

    Args:
        recommendations: Dicionário user_id -> lista recomendada.
        ground_truth: Dicionário user_id -> itens relevantes.
        ks: Lista de valores de K.

    Returns:
        Dicionário com métricas agregadas.
    """
    metric_names = ["precision", "recall", "ndcg", "map", "hit_rate"]
    results: dict[str, float] = {}
    for k in ks:
        for name in metric_names:
            strategy = get_metric(name)
            scores = [
                strategy.compute(list(ground_truth.get(user, set())), recs, k)
                for user, recs in recommendations.items()
                if user in ground_truth
            ]
            results[f"{name}_at_{k}"] = float(np.mean(scores)) if scores else 0.0
    results["n_users_evaluated"] = len(recommendations)
    return results


def generate_mlp_recommendations(
    model: NeuralCollaborativeFiltering,
    encoder: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks: list[int],
    device: torch.device,
) -> dict[int, list[int]]:
    """Gera recomendações do MLP para todos os usuários do teste.

    Args:
        model: Modelo MLP treinado.
        encoder: Dicionário com user2idx e item2idx.
        train: DataFrame de treino.
        test: DataFrame de teste.
        ks: Lista de valores de K.
        device: Dispositivo de execução.

    Returns:
        Dicionário user_id -> lista recomendada (max K).
    """
    user2idx = encoder["user2idx"]
    item2idx = encoder["item2idx"]
    seen = build_seen_items(train)
    max_k = max(ks)
    recommendations: dict[int, list[int]] = {}
    for user_id in test["user_id"].unique():
        recommendations[user_id] = recommend_mlp(
            model, user_id, user2idx, item2idx, seen.get(user_id, set()), max_k, device
        )
    return recommendations


def generate_baseline_recommendations(
    baseline: object,
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks: list[int],
) -> dict[int, list[int]]:
    """Gera recomendações de um baseline para todos os usuários do teste.

    Args:
        baseline: Instância de baseline.
        train: DataFrame de treino.
        test: DataFrame de teste.
        ks: Lista de valores de K.

    Returns:
        Dicionário user_id -> lista recomendada (max K).
    """
    seen = build_seen_items(train)
    max_k = max(ks)
    recommendations: dict[int, list[int]] = {}
    for user_id in test["user_id"].unique():
        recommendations[user_id] = recommend_baseline(
            baseline, user_id, seen.get(user_id, set()), max_k
        )
    return recommendations


def save_metrics(metrics: dict[str, dict[str, float]], metrics_path: Path) -> None:
    """Persiste as métricas em formato JSON.

    Args:
        metrics: Dicionário de métricas por modelo.
        metrics_path: Diretório de destino.
    """
    metrics_path.mkdir(parents=True, exist_ok=True)
    output = metrics_path / "metrics.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Métricas salvas em %s", output)


def main() -> None:
    """Executa o stage de avaliação."""
    set_seeds()
    configure_mlflow()

    config = load_experiment_config()
    ks = config["metrics"]["ks"]
    relevance_threshold = config["metrics"]["relevance_threshold"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_path = Path(settings.data_processed_path)
    models_path = Path(settings.models_path)
    metrics_path = Path("metrics")

    train, test = load_data(processed_path)
    model, encoder, baselines = load_artifacts(models_path)
    model = model.to(device)

    ground_truth = build_ground_truth(test, relevance_threshold)
    all_metrics: dict[str, dict[str, float]] = {}

    mlp_recs = generate_mlp_recommendations(model, encoder, train, test, ks, device)
    all_metrics["mlp"] = evaluate_model(mlp_recs, ground_truth, ks)

    for name, baseline in baselines.items():
        recs = generate_baseline_recommendations(baseline, train, test, ks)
        all_metrics[name] = evaluate_model(recs, ground_truth, ks)

    save_metrics(all_metrics, metrics_path)

    with mlflow.start_run(run_name="evaluate"):
        mlflow.log_params(
            {
                "ks": ks,
                "relevance_threshold": relevance_threshold,
                "models_evaluated": ",".join(sorted(all_metrics)),
            }
        )
        for model_name, model_metrics in all_metrics.items():
            mlflow.log_metrics(
                {f"{model_name}_{k}": v for k, v in model_metrics.items()}
            )
        mlflow.log_artifact(str(metrics_path / "metrics.json"))


if __name__ == "__main__":
    main()
