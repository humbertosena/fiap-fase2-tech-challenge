# ADR-002: Arquitetura do Sistema

## Status

Aceito

## Contexto

O sistema precisa suportar experimentação, treinamento, versionamento, tracking e inferência de forma modular e escalável. A arquitetura deve separar responsabilidades e permitir evolução independente dos componentes.

## Decisão

Adotar uma arquitetura em camadas com pipeline de dados DVC, tracking MLflow e API FastAPI:

```text
Dados brutos → Prepare → Feature Engineering → Train → Evaluate → MLflow Registry → FastAPI Inference
```

## Componentes Principais

- `src/recommender/data/`: ingestão, validação e preprocessamento.
- `src/recommender/models/`: implementações de MLP PyTorch e baselines sklearn.
- `src/recommender/training/`: loops de treinamento e callbacks.
- `src/recommender/evaluation/`: métricas de ranking @K.
- `src/recommender/registry/`: integração com MLflow Model Registry.
- `src/recommender/schemas/`: contratos de dados com Pydantic.
- `src/recommender/api/`: serviço REST de inferência.

## Consequências

- **Positivas**: modularidade, testabilidade, fácil substituição de modelos e estratégias.
- **Negativas**: maior número de módulos e necessidade de documentação clara.

## Decisores

Humberto Sena Santos
