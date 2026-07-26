"""API REST do sistema de recomendação com FastAPI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from recommender.api.recommendation_service import (
    MODEL_NAME,
    get_recommendations,
    load_production_model,
)
from recommender.schemas.recommendation import (
    ErrorResponse,
    HealthResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from recommender.utils.config import settings
from recommender.utils.logging_config import get_logger

logger = get_logger(__name__)

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="FIAP Fase 2 Recommender API",
    version="0.1.0",
    description=(
        "API de recomendação de produtos servida pelo modelo em produção "
        "no MLflow Model Registry (alias @production)."
    ),
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def _now_iso() -> str:
    """Retorna timestamp UTC no formato ISO."""
    return datetime.now(timezone.utc).isoformat()


def _error_response(message: str, status_code: int) -> JSONResponse:
    """Monta resposta padronizada de erro."""
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(ErrorResponse(detail=message)),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Trata erros de validação retornando ErrorResponse."""
    logger.warning("Erro de validação em %s: %s", request.url, exc)
    return _error_response(str(exc), status.HTTP_422_UNPROCESSABLE_CONTENT)


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Trata exceções genéricas retornando ErrorResponse."""
    logger.error("Erro inesperado em %s: %s", request.url, exc)
    return _error_response(
        "Erro interno do servidor.", status.HTTP_500_INTERNAL_SERVER_ERROR
    )


@app.get("/health", response_model=HealthResponse, tags=["health"])
@limiter.limit("60/minute")
async def health_check(request: Request) -> HealthResponse:
    """Retorna status de saúde da API."""
    return HealthResponse(status="ok", timestamp=_now_iso())


@app.get("/ready", tags=["health"])
@limiter.limit("30/minute")
async def readiness_check(request: Request) -> JSONResponse:
    """Verifica se a API está pronta para atender recomendações."""
    version_file = Path(settings.models_path) / "production_version.txt"
    if not version_file.exists():
        logger.warning("Readiness falhou: %s não encontrado", version_file)
        return _error_response(
            "Modelo de produção não disponível", status.HTTP_503_SERVICE_UNAVAILABLE
        )

    try:
        load_production_model()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Readiness falhou ao carregar modelo: %s", exc)
        return _error_response(
            "Modelo de produção não carregável", status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=jsonable_encoder(
            {"status": "ready", "timestamp": _now_iso(), "model": MODEL_NAME}
        ),
    )


@app.post("/recommend", response_model=RecommendationResponse, tags=["recommendations"])
@limiter.limit("30/minute")
async def recommend(
    request: Request, body: RecommendationRequest
) -> RecommendationResponse:
    """Gera recomendações personalizadas para um usuário."""
    logger.info(
        "Recomendação solicitada: user=%s top_k=%s exclude_seen=%s",
        body.user_id,
        body.top_k,
        body.exclude_seen,
    )
    return get_recommendations(
        user_id=body.user_id,
        top_k=body.top_k,
        exclude_seen=body.exclude_seen,
    )
