"""Métricas de ranking @K para sistemas de recomendação."""

from __future__ import annotations

import math


def precision_at_k(ground_truth: list[int], recommended: list[int], k: int) -> float:
    """Calcula Precision@K.

    Args:
        ground_truth: Itens relevantes do usuário.
        recommended: Itens recomendados ordenados por relevância.
        k: Tamanho da lista de recomendações.

    Returns:
        Proporção de itens recomendados em top-K que são relevantes.
    """
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / len(top_k)


def recall_at_k(ground_truth: list[int], recommended: list[int], k: int) -> float:
    """Calcula Recall@K.

    Args:
        ground_truth: Itens relevantes do usuário.
        recommended: Itens recomendados ordenados por relevância.
        k: Tamanho da lista de recomendações.

    Returns:
        Proporção de itens relevantes presentes em top-K.
    """
    if not ground_truth:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / len(ground_truth)


def _dcg_at_k(relevances: list[float], k: int) -> float:
    """Calcula DCG@K para uma lista de relevâncias ordenada."""
    return sum(
        rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]) if rel
    )


def ndcg_at_k(ground_truth: list[int], recommended: list[int], k: int) -> float:
    """Calcula NDCG@K.

    Args:
        ground_truth: Itens relevantes do usuário.
        recommended: Itens recomendados ordenados por relevância.
        k: Tamanho da lista de recomendações.

    Returns:
        NDCG@K normalizado pelo DCG ideal.
    """
    top_k = recommended[:k]
    if not top_k or not ground_truth:
        return 0.0
    relevances = [1.0 if item in ground_truth else 0.0 for item in top_k]
    ideal = [1.0] * min(len(ground_truth), k)
    dcg = _dcg_at_k(relevances, k)
    idcg = _dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(
    ground_truth: list[int], recommended: list[int], k: int
) -> float:
    """Calcula Average Precision@K."""
    top_k = recommended[:k]
    if not top_k or not ground_truth:
        return 0.0
    hits = 0
    score = sum(
        (hits := hits + 1) / (idx + 1)
        for idx, item in enumerate(top_k)
        if item in ground_truth
    )
    return score / min(len(ground_truth), k)


def hit_rate_at_k(ground_truth: list[int], recommended: list[int], k: int) -> float:
    """Calcula Hit Rate@K.

    Args:
        ground_truth: Itens relevantes do usuário.
        recommended: Itens recomendados ordenados por relevância.
        k: Tamanho da lista de recomendações.

    Returns:
        1.0 se pelo menos um item relevante está em top-K, caso contrário 0.0.
    """
    top_k = recommended[:k]
    return 1.0 if any(item in ground_truth for item in top_k) else 0.0
