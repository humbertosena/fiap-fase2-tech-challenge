"""Preparação do dataset MovieLens 100K para o pipeline DVC."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import mlflow
import pandas as pd

from recommender.utils.config import settings
from recommender.utils.logging_config import get_logger
from recommender.utils.mlflow_utils import configure_mlflow
from recommender.utils.seeds import set_seeds

logger = get_logger(__name__)

MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download_dataset(zip_path: Path) -> None:
    """Baixa o arquivo ZIP do MovieLens 100K.

    Args:
        zip_path: Caminho onde o arquivo ZIP será salvo.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        logger.info("Dataset já baixado em %s", zip_path)
        return
    logger.info("Baixando MovieLens 100K...")
    urllib.request.urlretrieve(MOVIELENS_100K_URL, zip_path)
    logger.info("Download concluído: %s", zip_path)


def extract_dataset(zip_path: Path, extract_dir: Path) -> None:
    """Extrai o dataset para o diretório de dados brutos.

    Args:
        zip_path: Caminho do arquivo ZIP.
        extract_dir: Diretório de destino da extração.
    """
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    logger.info("Dataset extraído em %s", extract_dir)


def build_interactions(extract_dir: Path, output_path: Path) -> None:
    """Gera o CSV de interações a partir do arquivo u.data.

    Args:
        extract_dir: Diretório onde o MovieLens foi extraído.
        output_path: Caminho do CSV de interações a ser gerado.
    """
    data_file = extract_dir / "ml-100k" / "u.data"
    columns = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(
        data_file,
        sep="\t",
        names=columns,
        engine="python",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Interações salvas em %s (%s registros)", output_path, len(df))


def main() -> None:
    """Executa o stage de preparação de dados."""
    set_seeds()
    configure_mlflow()

    raw_path = Path(settings.data_raw_path)
    zip_path = raw_path / "ml-100k.zip"
    extract_dir = raw_path
    interactions_path = raw_path / "interactions.csv"

    with mlflow.start_run(run_name="prepare"):
        download_dataset(zip_path)
        extract_dataset(zip_path, extract_dir)
        build_interactions(extract_dir, interactions_path)
        mlflow.log_param("dataset", "movielens-100k")
        mlflow.log_param("n_interactions", pd.read_csv(interactions_path).shape[0])


if __name__ == "__main__":
    main()
