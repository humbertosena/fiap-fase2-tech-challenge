"""Registro e promoção do modelo no MLflow Model Registry.

O melhor modelo (maior NDCG@10) é registrado e promovido via aliases
(``@staging`` -> ``@production``), mantendo também os stages legados para
compatibilidade com a UI. Quando o melhor modelo não é o MLP, o MLP é
registrado como versão adicional com o alias ``@challenger``, preservando
o modelo neural no Registry para comparação.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from recommender.utils.config import settings
from recommender.utils.experiment_config import load_experiment_config
from recommender.utils.logging_config import get_logger
from recommender.utils.mlflow_utils import configure_mlflow
from recommender.utils.seeds import set_seeds

logger = get_logger(__name__)

MODEL_NAME = "fiap-fase2-recommender"
PRODUCTION_THRESHOLD = 0.05
PRODUCTION_ALIAS = "production"
STAGING_ALIAS = "staging"
CHALLENGER_ALIAS = "challenger"

MODEL_DESCRIPTION = (
    "Recomendador de produtos do Tech Challenge FIAP Fase 2. As versões "
    "comparam o MLP PyTorch (NCF com BCE + negative sampling) com baselines "
    "Popular, Random e SVD; a promoção para @production exige NDCG@10 acima "
    "do threshold configurado."
)

ARTIFACT_PATHS = {
    "mlp": "mlp",
    "popular": "popular",
    "random": "random",
    "svd": "svd",
}


def load_metrics(metrics_path: Path) -> dict[str, dict[str, float]]:
    """Carrega métricas de avaliação.

    Args:
        metrics_path: Caminho do metrics.json.

    Returns:
        Dicionário de métricas por modelo.
    """
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


def select_best_model(metrics: dict[str, dict[str, float]]) -> tuple[str, float]:
    """Seleciona o modelo com maior NDCG@10.

    Args:
        metrics: Métricas por modelo.

    Returns:
        Tupla com nome do melhor modelo e seu NDCG@10.
    """
    best_model = max(metrics.items(), key=lambda x: x[1].get("ndcg_at_10", 0.0))
    return best_model[0], best_model[1]["ndcg_at_10"]


def get_last_train_run_id(client: MlflowClient, experiment_id: str) -> str:
    """Recupera o run_id do último treinamento.

    Args:
        client: Cliente MLflow.
        experiment_id: ID do experimento.

    Returns:
        run_id do último run de treino.
    """
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.mlflow.runName = 'train'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("Nenhum run de treinamento encontrado")
    return runs[0].info.run_id


def register_version(
    client: MlflowClient,
    run_id: str,
    artifact_path: str,
    model_type: str,
    ndcg_at_10: float,
) -> int:
    """Registra uma versão do modelo com tags descritivas.

    Args:
        client: Cliente MLflow.
        run_id: Run de origem dos artefatos.
        artifact_path: Caminho do artefato do modelo dentro do run.
        model_type: Tipo do modelo (mlp, popular, random, svd).
        ndcg_at_10: NDCG@10 do modelo na avaliação.

    Returns:
        Número da versão registrada.
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"
    registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    version = int(registered.version)
    client.set_model_version_tag(MODEL_NAME, str(version), "model_type", model_type)
    client.set_model_version_tag(
        MODEL_NAME, str(version), "ndcg_at_10", f"{ndcg_at_10:.4f}"
    )
    logger.info("Modelo registrado: %s v%s (fonte: %s)", MODEL_NAME, version, model_uri)
    return version


def describe_registered_model(client: MlflowClient) -> None:
    """Garante descrição e tags no modelo registrado."""
    client.update_registered_model(MODEL_NAME, description=MODEL_DESCRIPTION)
    client.set_registered_model_tag(MODEL_NAME, "project", "fiap-fase2-tech-challenge")
    client.set_registered_model_tag(MODEL_NAME, "task", "recommendation")


def promote(client: MlflowClient, version: int, alias: str, stage: str) -> None:
    """Promove uma versão via alias (recomendado) e stage (legado).

    Args:
        client: Cliente MLflow.
        version: Número da versão a promover.
        alias: Alias destino (staging/production/challenger).
        stage: Stage legado equivalente (Staging/Production).
    """
    client.set_registered_model_alias(MODEL_NAME, alias, str(version))
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )
    logger.info("Versão %s promovida: alias @%s / stage %s", version, alias, stage)


def save_production_version(
    models_path: Path, run_id: str, version: int, model_name: str
) -> None:
    """Salva arquivo com informações da versão em produção.

    Args:
        models_path: Diretório de modelos.
        run_id: run_id do modelo.
        version: Versão registrada.
        model_name: Nome do modelo registrado.
    """
    models_path.mkdir(parents=True, exist_ok=True)
    info = {
        "run_id": run_id,
        "version": version,
        "model_name": model_name,
        "alias": PRODUCTION_ALIAS,
    }
    with open(models_path / "production_version.txt", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    logger.info(
        "Versão de produção salva em %s", models_path / "production_version.txt"
    )


def register_mlp_challenger(
    client: MlflowClient, run_id: str, metrics: dict[str, dict[str, float]]
) -> None:
    """Registra o MLP como versão challenger quando ele não é o campeão."""
    mlp_ndcg = metrics.get("mlp", {}).get("ndcg_at_10", 0.0)
    version = register_version(client, run_id, ARTIFACT_PATHS["mlp"], "mlp", mlp_ndcg)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER_ALIAS, str(version))
    client.transition_model_version_stage(
        name=MODEL_NAME, version=version, stage="Staging"
    )
    logger.info("MLP registrado como challenger: v%s (@%s)", version, CHALLENGER_ALIAS)


def main() -> None:
    """Executa o registro e promoção do modelo."""
    set_seeds()
    configure_mlflow()

    config = load_experiment_config()
    threshold = config.get("registry", {}).get(
        "production_threshold", PRODUCTION_THRESHOLD
    )

    metrics_path = Path("metrics") / "metrics.json"
    models_path = Path(settings.models_path)

    metrics = load_metrics(metrics_path)
    best_name, best_ndcg = select_best_model(metrics)
    logger.info("Melhor modelo: %s (NDCG@10=%.4f)", best_name, best_ndcg)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(settings.project_name)
    if experiment is None:
        raise RuntimeError("Experimento não encontrado")
    run_id = get_last_train_run_id(client, experiment.experiment_id)

    artifact_path = ARTIFACT_PATHS.get(best_name, "model")
    version = register_version(client, run_id, artifact_path, best_name, best_ndcg)
    describe_registered_model(client)
    promote(client, version, STAGING_ALIAS, "Staging")

    if best_ndcg >= threshold:
        promote(client, version, PRODUCTION_ALIAS, "Production")
        save_production_version(models_path, run_id, version, MODEL_NAME)
    else:
        logger.warning(
            "NDCG@10 %.4f abaixo do threshold %.4f; não promovido para Production",
            best_ndcg,
            threshold,
        )

    if best_name != "mlp":
        register_mlp_challenger(client, run_id, metrics)


if __name__ == "__main__":
    main()
