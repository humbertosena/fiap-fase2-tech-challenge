"""Schemas Pydantic para a API de recomendação."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ItemScore(BaseModel):
    """Item recomendado com seu score de relevância."""

    item_id: int = Field(..., ge=1, description="ID do item recomendado.")
    score: float = Field(..., description="Score de relevância predito.")


class RecommendationRequest(BaseModel):
    """Requisição para recomendação personalizada."""

    user_id: int = Field(..., ge=1, description="ID do usuário.")
    top_k: int = Field(10, ge=1, le=100, description="Número de recomendações.")
    exclude_seen: bool = Field(
        True, description="Se deve excluir itens já vistos pelo usuário."
    )


class RecommendationResponse(BaseModel):
    """Resposta com recomendações personalizadas."""

    user_id: int = Field(..., description="ID do usuário.")
    recommendations: list[ItemScore] = Field(
        ..., description="Lista de itens recomendados."
    )
    model_version: str = Field(..., description="Versão do modelo em produção.")
    model_name: str = Field(..., description="Nome do modelo registrado.")


class HealthResponse(BaseModel):
    """Resposta do health check."""

    status: str = Field(..., description="Status da aplicação.")
    timestamp: str = Field(..., description="Timestamp ISO da resposta.")


class ErrorResponse(BaseModel):
    """Resposta padronizada para erros."""

    detail: str = Field(..., description="Descrição do erro.")
