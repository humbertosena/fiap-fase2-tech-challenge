# Model Card — Sistema de Recomendação de Produtos (FIAP Fase 2)

## 1. Detalhes do Modelo

- **Nome do modelo registrado**: `fiap-fase2-recommender`
- **Versão em produção (`@production`)**: SVD baseline — vencedor do gate automático de métrica (NDCG@10).
- **Versão challenger (`@challenger`)**: MLP PyTorch (Neural Collaborative Filtering), mantida no Registry para comparação e evolução.
- **Autores**: Humberto Sena Santos
- **Frameworks**: PyTorch (MLP) e Scikit-Learn (`TruncatedSVD` e demais baselines).
- **Promoção**: fluxo Staging → Production automatizado no stage `register` do DVC, via aliases do MLflow (`@staging`, `@production`) mantendo também os stages legados.

## 2. Objetivo e Uso

O sistema recomenda filmes/produtos personalizados com base em interações históricas (ratings). O modelo em produção é exposto via API REST (`POST /recommend`) e retorna um ranking top-K de itens.

### Casos de uso esperados

- Recomendação de filmes em plataformas de streaming.
- Sugestão de produtos em e-commerce.
- Descoberta de catálogo em aplicações com interações usuário-item.

### Restrições de uso

- Não deve ser usado para recomendações sensíveis (saúde, finanças, emprego) sem avaliação adicional.
- Performance pode degradar para catálogos muito grandes sem otimizações (milhões de itens).

## 3. Dados de Treinamento

- **Dataset**: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)
- **Interações**: ~100.000 ratings de 943 usuários para 1.682 filmes.
- **Split**: 80% treino / 20% teste, temporal por usuário (as interações mais recentes de cada usuário vão para o teste).
- **Pré-processamento**:
  - Filtro de cold-start (mínimo de 5 interações por usuário/item).
  - Mapeamento de `user_id` e `item_id` para índices densos (`user2idx`, `item2idx`).
  - Itens considerados relevantes na avaliação: rating ≥ 4.0.

## 4. Formulação do Problema e Objetivo de Treino

A avaliação é feita com métricas de **ranking implícito** (Precision/Recall/NDCG/MAP/HitRate @K). Por isso, o MLP é treinado com objetivo alinhado ao ranking:

- **Positivos**: interações de treino com rating ≥ 4.0 (mesmo threshold da avaliação).
- **Negativos**: para cada positivo, 4 itens não vistos pelo usuário são amostrados (reamostragem a cada época).
- **Loss**: `BCEWithLogitsLoss` sobre os logits do MLP.
- **Early stopping**: patience = 5 sobre a valid loss, com **restore do melhor checkpoint** antes da persistência.

Em versão anterior, o MLP era treinado com `MSELoss` sobre ratings explícitos e avaliado por ranking implícito — um descasamento de objetivo que o deixava abaixo de todos os baselines (NDCG@10 = 0.024). Com o objetivo corrigido, o NDCG@10 do MLP subiu ~4.5× (0.024 → 0.106).

## 5. Hiperparâmetros e Configuração

| Parâmetro (MLP) | Valor |
|---|---|
| `embedding_dim` | 32 |
| `hidden_dims` | [128, 64, 32] |
| `dropout` | 0.2 |
| `epochs` (máx.) | 30 |
| `lr` | 0.001 |
| `batch_size` | 256 |
| `early_stopping_patience` | 5 |
| `negative_samples` | 4 |
| `relevance_threshold` | 4.0 |

| Parâmetro (SVD) | Valor |
|---|---|
| `n_components` | 50 (limitado a nº de itens − 1) |
| `random_state` | 42 |

`embedding_dim` ∈ {32, 64} foi comparado via runs do MLflow; 64 não trouxe ganho (NDCG@10 0.104 vs 0.106) e 32 foi mantido. O pipeline DVC garante reprodutibilidade do pré-processamento ao registro; a seed global (42) vem do `.env` (Pydantic Settings).

## 6. Métricas de Performance

Métricas computadas sobre 943 usuários do conjunto de teste.

### @5

| Modelo | Precision@5 | Recall@5 | NDCG@5 | MAP@5 | Hit Rate@5 |
|---|---:|---:|---:|---:|---:|
| MLP | 0.0994 | 0.0450 | 0.1102 | 0.0683 | 0.3186 |
| Popular | 0.0809 | 0.0421 | 0.0921 | 0.0547 | 0.2867 |
| Random | 0.0097 | 0.0043 | 0.0093 | 0.0043 | 0.0452 |
| **SVD** | **0.1261** | **0.0799** | **0.1406** | **0.0864** | **0.4157** |

### @10

| Modelo | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|---:|
| MLP | 0.0832 | 0.0788 | 0.1064 | 0.0521 | 0.4377 |
| Popular | 0.0770 | 0.0788 | 0.0978 | 0.0458 | 0.4432 |
| Random | 0.0089 | 0.0074 | 0.0097 | 0.0033 | 0.0805 |
| **SVD** | **0.1103** | **0.1364** | **0.1475** | **0.0744** | **0.5700** |

### Interpretação dos resultados

- O **SVD** lidera todas as métricas e permanece em `@production`. Em um dataset pequeno e relativamente denso como o MovieLens 100K, a fatoração linear da matriz usuário-item captura muito bem a estrutura de preferências, com pouquíssimos hiperparâmetros para ajustar.
- O **MLP**, com o objetivo de treino corrigido (BCE + negative sampling), passou a **superar o baseline Popular** nas métricas de precisão e ordenação (NDCG@5 0.110 vs 0.092; Precision@5 0.099 vs 0.081) — ou seja, personaliza de fato. A literatura de NCF indica que a vantagem de modelos neurais aparece com volumes de dados maiores e features adicionais (contexto, conteúdo); com 943 usuários, o SVD segue sendo a escolha racional para produção.
- O baseline **Popular** confirma o viés de popularidade do dataset, mas não personaliza.
- O **Random** estabelece o piso esperado de performance.
- A decisão campeão/challenger fica registrada no MLflow Model Registry: SVD em `@production`, MLP em `@challenger`, ambos com tags de `model_type` e `ndcg_at_10`.

## 7. Ambiente de Treinamento

- **Hardware**: CPU local (macOS) / container Linux CPU-only.
- **Software**:
  - Python 3.12 (`.python-version`), pacote instalável via uv (`uv sync`)
  - PyTorch (CPU), scikit-learn, pandas, numpy
  - MLflow (tracking + Model Registry com aliases)
  - DVC (pipeline de 5 stages + remote local versionado)
- **Reprodutibilidade**: seed fixa em 42 para `random`, `numpy` e `torch`, aplicada em todos os entry points.

## 8. Instruções de Reprodução

```bash
# 1. Instalar dependências
uv sync

# 2. Configurar o ambiente
cp .env.example .env
uv run python scripts/validate_env.py

# 3. Executar o pipeline completo
uv run dvc repro

# 4. (Alternativa) Materializar dados/modelos sem reexecutar
uv run dvc pull

# 5. Verificar métricas
cat metrics/metrics.json

# 6. Subir a API
uv run uvicorn recommender.api.main:app --reload
```

O pipeline possui 5 stages: `prepare`, `feature_eng`, `train`, `evaluate`, `register`.

## 9. Limitações, Vieses e Considerações Éticas

- **Cold start**: novos usuários sem histórico recebem recomendações vazias ou genéricas.
- **Viés de popularidade**: o dataset favorece filmes populares; recomendações podem sub-representar itens de nicho.
- **Falsos negativos no treino**: o negative sampling assume que itens não vistos são irrelevantes — usuários podem simplesmente não ter encontrado o item.
- **Diversidade e fairness**: não foram aplicadas métricas de cobertura de catálogo ou equidade entre grupos demográficos.
- **Dados sensíveis**: MovieLens é anonimizado; em produção, dados reais devem respeitar LGPD/GDPR.
- **Drift**: o modelo foi treinado em um snapshot específico; mudanças de comportamento degradam a performance ao longo do tempo.

## 10. Referências

- MovieLens 100K Dataset: <https://grouplens.org/datasets/movielens/100k/>
- He et al., *Neural Collaborative Filtering* (WWW 2017): <https://arxiv.org/abs/1708.05031>
- Rendle et al., *Neural Collaborative Filtering vs. Matrix Factorization Revisited* (RecSys 2020): <https://arxiv.org/abs/2005.09683>
- Scikit-Learn TruncatedSVD: <https://scikit-learn.org/stable/modules/decomposition.html#truncated-singular-value-decomposition>
- MLflow Model Registry (aliases): <https://mlflow.org/docs/latest/model-registry.html>
- DVC: <https://dvc.org/>
