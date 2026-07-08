# ADR-005: Design Patterns

## Status

Aceito

## Contexto

Para manter o código limpo, extensível e alinhado aos requisitos de clean code e SOLID do Tech Challenge, é necessário adotar padrões de projeto que desacoplem a criação de modelos e o cálculo de métricas de avaliação.

## Decisão

Utilizar os padrões **Factory** e **Strategy** como principais padrões de projeto do sistema.

## Padrões Escolhidos

- **Factory**: `ModelFactory` (`src/recommender/models/factory.py`) centraliza a criação dos modelos registrados — `mlp` (`NeuralCollaborativeFiltering`, PyTorch), `popular`, `random` e `svd` (baselines Scikit-Learn) — sem expor a lógica de construção ao cliente. Os baselines compartilham a interface abstrata `BaseRecommender` (`src/recommender/models/base.py`), que padroniza `fit`/`recommend`.
- **Strategy**: `MetricStrategy` (`src/recommender/evaluation/strategy.py`) define a interface das métricas de ranking, com cinco estratégias intercambiáveis — `PrecisionAtK`, `RecallAtK`, `NDCGAtK`, `MAPAtK` e `HitRateAtK` — resolvidas em runtime por `get_metric(name)`.

## Consequências

- **Positivas**: fácil adição de novos modelos e métricas sem alterar os consumidores; código testável e coeso (`tests/unit/test_factory.py`, `tests/unit/test_metrics.py`).
- **Negativas**: introdução de classes/interfaces adicionais, exigindo familiaridade com os padrões.

## Decisores

Humberto Sena Santos
