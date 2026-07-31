# FIAP Fase 2 — Sistema de Recomendação de Produtos

Sistema de recomendação de produtos (filmes/produtos de e-commerce) construído com PyTorch MLP, Scikit-Learn baselines, DVC, MLflow e FastAPI. Projeto desenvolvido como Tech Challenge da Fase 2 da pós-graduação em Machine Learning Engineering da FIAP.

## Visão Executiva

O objetivo é entregar um pipeline completo de machine learning para recomendação personalizada, cobrindo desde a ingestão de dados até a inferência via API. Utilizamos o dataset público **MovieLens 100K** como exemplo de catálogo de produtos/filmes.

### Resultados

O MLP neural (Neural Collaborative Filtering) é treinado como **ranker implícito** — BCE com negative sampling — alinhando o objetivo de treino às métricas de ranking da avaliação. Quatro modelos são comparados com 5 métricas @5 e @10:

| Métrica @10 | MLP (PyTorch) | Popular | Random | SVD |
|---|---:|---:|---:|---:|
| Precision | 0.0832 | 0.0770 | 0.0089 | **0.1103** |
| Recall | 0.0788 | 0.0788 | 0.0074 | **0.1364** |
| NDCG | 0.1064 | 0.0978 | 0.0097 | **0.1475** |
| MAP | 0.0521 | 0.0458 | 0.0033 | **0.0744** |
| Hit Rate | 0.4377 | 0.4432 | 0.0805 | **0.5700** |

O **SVD** venceu a comparação e foi promovido para o alias **`@production`** no MLflow Model Registry (gate automático por NDCG@10); o **MLP** supera o baseline de popularidade nas principais métricas e fica registrado como **`@challenger`**. A análise completa (incluindo o porquê de o SVD ainda liderar neste dataset) está no [Model Card](docs/model_card.md).

A solução inclui:

- Modelo neural MLP com embeddings de usuários e itens (PyTorch), treinado com BCE + negative sampling e early stopping com restore do melhor checkpoint.
- Baselines clássicos de recomendação: Popular, Random e SVD (Scikit-Learn).
- Versionamento de dados e pipeline reproduzível com DVC (5 stages + remote local versionado, com suporte a `dvc pull`).
- Tracking de experimentos e Model Registry com MLflow (aliases `@production`/`@staging`/`@challenger`).
- API REST para inferência com FastAPI, rate limiting e health checks.
- Containerização com Docker multi-stage, imagem CPU-only e usuário não-root.

## Estrutura de Pastas

```text
fiap-fase2-tech-challenge/
├── configs/                  # Configurações de experimentos (YAML)
├── data/
│   ├── raw/                  # Dados brutos (DVC)
│   ├── processed/            # Dados processados (DVC)
│   └── dvc_remote/           # Remote local do DVC (versionado p/ dvc pull)
├── docs/
│   ├── adr/                  # Architecture Decision Records
│   ├── api.md                # Documentação da API
│   ├── ml_canvas.md          # ML Canvas do projeto
│   └── model_card.md         # Model Card detalhado
├── infra/
│   └── docker/               # Entrypoint e auxiliares de Docker
├── metrics/                  # Métricas finais (metrics.json)
├── models/                   # Artefatos exportados (DVC)
├── scripts/
│   └── validate_env.py       # Validação de variáveis de ambiente
├── src/recommender/
│   ├── api/                  # FastAPI + serviço de inferência
│   ├── data/                 # Ingestão e feature engineering
│   ├── evaluation/           # Métricas @K (padrão Strategy)
│   ├── models/               # MLP PyTorch e baselines sklearn (Factory)
│   ├── registry/             # MLflow Model Registry
│   ├── schemas/              # Schemas Pydantic
│   ├── training/             # Treinamento neural
│   └── utils/                # seeds, logging, config
├── tests/
│   ├── integration/          # Testes de integração da API
│   ├── schema/               # Validação de contratos Pydantic
│   ├── smoke/                # Testes de sanidade
│   └── unit/                 # Testes unitários
├── .env.example
├── docker-compose.yml
├── dvc.yaml
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Arquitetura End-to-End

```mermaid
flowchart LR
    subgraph Fonte["Fonte de Dados"]
        A[MovieLens 100K<br/>ratings/items/users]
    end

    subgraph Pipeline["Pipeline de Dados (DVC)"]
        B[prepare] --> C[feature_eng]
        C --> D[train]
        D --> E[evaluate]
        E --> F[register]
    end

    subgraph Tracking["Tracking & Registry"]
        G[MLflow Tracking]
        H[MLflow Model Registry<br/>@production / @challenger]
    end

    subgraph Servico["Serviço de Inferência"]
        I[(Modelo @production)]
        J[FastAPI]
    end

    A --> B
    D --> G
    E --> G
    F --> H
    H --> I
    I --> J
    J --> K[Clientes /<br/>Consumidores]
```

## Instalação

1. Clone o repositório:

```bash
git clone https://github.com/humbertosena/fiap-fase2-tech-challenge.git
cd fiap-fase2-tech-challenge
```

2. Instale as dependências com uv (inclui o grupo `dev` por padrão; use `--no-dev` para instalação de produção):

```bash
uv sync
```

O projeto é empacotado (`recommender` é instalado em modo editável no venv) — nenhum ajuste de `PYTHONPATH` é necessário.

3. Copie e ajuste as variáveis de ambiente:

```bash
cp .env.example .env
```

4. Valide o ambiente:

```bash
uv run python scripts/validate_env.py
```

## Execução do Pipeline

Execute o pipeline completo com DVC:

```bash
uv run dvc repro
```

O pipeline executa os stages: `prepare`, `feature_eng`, `train`, `evaluate`, `register`.

Para confirmar que tudo está atualizado:

```bash
uv run dvc status
```

### Recuperando dados e modelos sem reexecutar

O remote local do DVC (`data/dvc_remote/`) é versionado no repositório. Após um clone limpo, é possível materializar dados e modelos diretamente:

```bash
uv run dvc pull
```

## Execução da API

Suba a API localmente:

```bash
uv run uvicorn recommender.api.main:app --reload --host 0.0.0.0 --port 8000
```

Acesse:

- API docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`
- Ready: `http://localhost:8000/ready`

Exemplo de recomendação:

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 10, "exclude_seen": true}'
```

## Execução com Docker

Build e suba os containers (MLflow server → treino via `dvc repro` → API):

```bash
docker compose up --build
```

A API estará disponível em `http://localhost:8000` e o MLflow em `http://localhost:5000`. A imagem usa torch CPU-only (sem stack CUDA), roda como usuário não-root e o MLflow server é fixado em versão exata com `--serve-artifacts` (artefatos trafegam via HTTP, sem volumes compartilhados entre serviços).

## Testes

Execute todos os testes:

```bash
uv run pytest
```

Execute por categoria:

```bash
uv run pytest -m unit
uv run pytest -m integration
uv run pytest -m schema
uv run pytest -m smoke
```

## Qualidade de Código

```bash
uv run ruff check .
uv run ruff format .
```

O linting cobre também docstrings (pydocstyle, convenção Google) e roda no pre-commit.

## Artefatos e Documentação

- [ML Canvas](docs/ml_canvas.md)
- [Model Card](docs/model_card.md)
- [Documentação da API](docs/api.md)
- [Architecture Decision Records](docs/adr/)

## Autores

- Humberto Sena Santos

## Vídeo STAR

- 🎬 Em gravação — o link será publicado aqui.

## Licença

MIT — veja o arquivo [pyproject.toml](pyproject.toml) para informações de autoria.
