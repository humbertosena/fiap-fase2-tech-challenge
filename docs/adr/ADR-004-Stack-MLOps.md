# ADR-004: Stack MLOps

## Status

Aceito

## Contexto

O projeto exige versionamento de dados, reprodutibilidade de experimentos e registro de modelos. A stack MLOps deve ser open-source, leve e integrável ao fluxo de desenvolvimento local.

## Decisão

Utilizar **DVC** para versionamento de dados/pipeline e **MLflow** para tracking e Model Registry.

## Alternativas Consideradas

- **DVC + MLflow**: padrão acadêmico e profissional, boa documentação.
- **Weights & Biases**: excelente UX, mas SaaS pago para recursos avançados.
- **Kubeflow**: poderoso, porém complexo demais para o escopo local desta fase.

## Consequências

- **Positivas**: reprodutibilidade total, rastreabilidade de experimentos e artefatos.
- **Negativas**: configuração inicial de remote local e backend SQLite do MLflow.

## Decisores

Humberto Sena Santos
