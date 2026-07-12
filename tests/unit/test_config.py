"""Testes unitários de configuração do projeto."""

from __future__ import annotations

from recommender.utils.config import Settings, settings
from recommender.utils.seeds import set_seeds


def test_settings_default_values() -> None:
    """Verifica se a instância singleton carrega os valores esperados."""
    assert settings.project_name == "fiap-fase2-recommender"
    assert settings.environment == "development"
    assert settings.random_seed == 42
    assert settings.api_port == 8000


def test_settings_custom_instance() -> None:
    """Verifica se uma instância customizada aceita valores via kwargs."""
    custom = Settings(
        project_name="test",
        environment="testing",
        random_seed=123,
        mlflow_tracking_uri="http://test",
        mlflow_artifact_root="./test",
        dvc_remote_path="./test",
        data_raw_path="./test",
        data_processed_path="./test",
        models_path="./test",
        api_host="127.0.0.1",
        api_port=9000,
    )
    assert custom.project_name == "test"
    assert custom.random_seed == 123
    assert custom.api_port == 9000


def test_set_seeds_does_not_raise() -> None:
    """Garante que set_seeds pode ser chamado sem exceções."""
    set_seeds(42)
