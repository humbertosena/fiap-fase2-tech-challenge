# ADR-003: Framework de API

## Status

Aceito

## Contexto

A inferência do modelo será exposta via API REST. O framework deve ser leve, moderno, com validação automática de contratos e boa integração com o ecossistema Python.

## Decisão

Utilizar **FastAPI** com servidor **Uvicorn**.

## Alternativas Consideradas

- **Flask**: maduro, mas sem suporte nativo a async e validação de schemas automática.
- **Django REST Framework**: robusto, porém pesado para um serviço de inferência.
- **FastAPI**: async nativo, documentação OpenAPI automática, integração nativa com Pydantic.

## Consequências

- **Positivas**: alta performance, geração automática de docs, type hints e validação de entrada.
- **Negativas**: curva de aprendizado para quem não conhece Pydantic e async/await.

## Decisores

Humberto Sena Santos
