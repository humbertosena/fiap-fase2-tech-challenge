"""Modelo neural de Collaborative Filtering baseado em MLP."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def _build_mlp_layers(
    input_dim: int, hidden_dims: Sequence[int], dropout: float
) -> list[nn.Module]:
    """Constrói as camadas da MLP."""
    layers: list[nn.Module] = []
    for dim in hidden_dims:
        layers.extend([nn.Linear(input_dim, dim), nn.ReLU(), nn.Dropout(dropout)])
        input_dim = dim
    layers.append(nn.Linear(input_dim, 1))
    return layers


class NeuralCollaborativeFiltering(nn.Module):
    """MLP que combina embeddings de usuário e item para ranking implícito.

    O modelo produz um logit de afinidade usuário-item; durante o treino a
    saída alimenta ``BCEWithLogitsLoss`` (feedback implícito com negative
    sampling) e, na inferência, o logit é usado diretamente para ordenar
    os candidatos.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 32,
        hidden_dims: Sequence[int] = (128, 64, 32),
        dropout: float = 0.2,
    ) -> None:
        """Inicializa a arquitetura MLP."""
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        layers = _build_mlp_layers(embedding_dim * 2, hidden_dims, dropout)
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass do modelo.

        Args:
            user_ids: Tensor com IDs de usuários.
            item_ids: Tensor com IDs de itens.

        Returns:
            Tensor 1-D com logits de afinidade usuário-item.
        """
        user_vec = self.user_embedding(user_ids)
        item_vec = self.item_embedding(item_ids)
        concat = torch.cat([user_vec, item_vec], dim=1)
        return self.mlp(concat).squeeze(-1)


class EarlyStopping:
    """Early stopping baseado em valid loss, com rastreio de melhora."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        """Inicializa o early stopping.

        Args:
            patience: Épocas sem melhora antes de parar.
            min_delta: Melhoria mínima considerada significativa.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: float | None = None
        self.should_stop = False
        self.improved = False

    def __call__(self, val_loss: float) -> bool:
        """Atualiza o estado e indica se deve parar.

        Após a chamada, ``improved`` indica se esta época obteve a melhor
        valid loss até o momento — usado para snapshot do melhor checkpoint.

        Args:
            val_loss: Valor atual da loss de validação.

        Returns:
            True se o treinamento deve ser interrompido.
        """
        self.improved = (
            self.best_loss is None or val_loss < self.best_loss - self.min_delta
        )
        if self.improved:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
