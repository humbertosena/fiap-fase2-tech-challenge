"""Configuração centralizada do projeto via Pydantic Settings."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações do projeto carregadas de variáveis de ambiente e do arquivo .env.

    Attributes:
        project_name: Nome do projeto.
        environment: Ambiente de execução (development, staging, production).
        random_seed: Semente fixa para reprodutibilidade de experimentos.
        mlflow_tracking_uri: URI do servidor de tracking do MLflow.
        mlflow_artifact_root: Caminho raiz para artefatos versionados pelo MLflow.
        dvc_remote_path: Caminho do remote storage do DVC.
        data_raw_path: Diretório dos dados brutos.
        data_processed_path: Diretório dos dados processados.
        models_path: Diretório de armazenamento de modelos exportados.
        api_host: Endereço em que a API será bindada.
        api_port: Porta em que a API será exposta.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_name: str
    environment: str
    random_seed: int
    mlflow_tracking_uri: str
    mlflow_artifact_root: str
    dvc_remote_path: str
    data_raw_path: str
    data_processed_path: str
    models_path: str
    api_host: str
    api_port: int


settings = Settings()
"""Instância singleton das configurações do projeto."""
