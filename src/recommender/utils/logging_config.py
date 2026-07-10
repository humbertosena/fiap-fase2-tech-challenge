"""Configuração padronizada de logging sem dependências extras."""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger configurado com formato padronizado.

    O handler escreve no stderr e evita handlers duplicados ao ser chamado
    múltiplas vezes para o mesmo nome.

    Args:
        name: Nome do logger, geralmente ``__name__``.

    Returns:
        Instância configurada de ``logging.Logger``.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger
