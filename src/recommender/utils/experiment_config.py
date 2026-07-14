"""Carregamento centralizado da configuração de experimentos YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from recommender.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_CONFIG_PATH = Path("configs/experiment_config.yaml")


def load_experiment_config(path: Path | str | None = None) -> dict[str, Any]:
    """Carrega o YAML de configuração do experimento.

    Args:
        path: Caminho do arquivo YAML. Padrão: ``configs/experiment_config.yaml``.

    Returns:
        Dicionário com a configuração do experimento.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info("Configuração de experimento carregada de %s", config_path)
    return config
