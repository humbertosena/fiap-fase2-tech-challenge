"""Testes de determinismo das seeds fixas."""

from __future__ import annotations

import numpy as np
import torch

from recommender.utils.seeds import set_seeds


def test_numpy_determinism() -> None:
    """Verifica reprodutibilidade de amostras numpy após fixar seed."""
    set_seeds(42)
    first = np.random.rand(10)

    set_seeds(42)
    second = np.random.rand(10)

    assert np.array_equal(first, second)


def test_torch_determinism() -> None:
    """Verifica reprodutibilidade de tensores torch após fixar seed."""
    set_seeds(42)
    first = torch.rand(10)

    set_seeds(42)
    second = torch.rand(10)

    assert torch.equal(first, second)
