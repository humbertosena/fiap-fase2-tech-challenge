"""Utilitários para configuração robusta do MLflow tracking."""

from __future__ import annotations

import logging
from urllib.parse import urlparse

import mlflow
import requests
from mlflow.exceptions import MlflowException

from recommender.utils.config import settings

logger = logging.getLogger(__name__)

LOCAL_TRACKING_URI = "sqlite:///mlflow.db"
REMOTE_HEALTH_TIMEOUT = 2


def _is_remote_uri(uri: str) -> bool:
    """Verifica se a URI de tracking é remota (http/https).

    Args:
        uri: URI do MLflow tracking.

    Returns:
        True se a URI for http ou https.
    """
    scheme = urlparse(uri).scheme.lower()
    return scheme in {"http", "https"}


def _remote_mlflow_available(uri: str) -> bool:
    """Testa rapidamente se o servidor MLflow remoto está acessível.

    Args:
        uri: URI base do servidor MLflow.

    Returns:
        True se o servidor responder dentro do timeout.
    """
    try:
        response = requests.get(
            f"{uri.rstrip('/')}/health",
            timeout=REMOTE_HEALTH_TIMEOUT,
        )
        return response.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.debug("MLflow remote indisponível: %s", exc)
        return False


def configure_mlflow() -> str:
    """Configura o tracking URI do MLflow com fallback para SQLite local.

    Returns:
        URI efetivamente utilizada para tracking.
    """
    configured_uri = settings.mlflow_tracking_uri

    if _is_remote_uri(configured_uri) and _remote_mlflow_available(configured_uri):
        mlflow.set_tracking_uri(configured_uri)
        logger.info("MLflow tracking remoto ativo: %s", configured_uri)
    else:
        if _is_remote_uri(configured_uri):
            logger.warning("Fallback para tracking local: %s", LOCAL_TRACKING_URI)
        mlflow.set_tracking_uri(LOCAL_TRACKING_URI)

    try:
        mlflow.set_experiment(settings.project_name)
    except MlflowException as exc:
        logger.warning("Não foi possível criar/recuperar experimento: %s", exc)

    return mlflow.get_tracking_uri()
