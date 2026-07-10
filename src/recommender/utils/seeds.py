"""Fixação de seeds para reprodutibilidade de experimentos."""

from __future__ import annotations

import random

import numpy as np
import torch

from recommender.utils.config import settings


def set_seeds(seed: int | None = None) -> None:
    """Configura seeds fixas para random, numpy e torch.

    Se nenhuma seed for informada, utiliza ``settings.random_seed``.

    Args:
        seed: Valor da semente. Padrão: ``settings.random_seed``.
    """
    seed_value = seed if seed is not None else settings.random_seed

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
