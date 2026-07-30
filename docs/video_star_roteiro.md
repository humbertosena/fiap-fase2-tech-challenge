# Roteiro do Vídeo STAR — FIAP Fase 2 Tech Challenge

> Duração alvo: **5 minutos**  
> Tema: Sistema de Recomendação de Produtos com PyTorch MLP, DVC, MLflow e Docker

---

## Introdução (30s)

- **Apresentação**: nome, RM, curso FIAP MLET.
- **Tema**: Tech Challenge Fase 2 — Sistema de Recomendação de Produtos.
- **Estrutura**: o vídeo seguirá o método STAR (Situation, Task, Action, Result).

---

## 1. Situation — Problema e Contexto (1 min)

**Fala sugerida**:
> "Uma empresa de e-commerce precisa recomendar produtos aos usuários com base no comportamento de navegação. O desafio é construir um pipeline completo de ML: desde a ingestão dos dados até a entrega de recomendações via API, seguindo boas práticas de engenharia de software, versionamento e operações de ML."

**Pontos a destacar**:
- Dataset escolhido: MovieLens 100K (≥ 100 mil interações user-item).
- Problema: prever quais itens um usuário vai gostar, dados seus ratings anteriores.
- Contexto acadêmico: FIAP Fase 2 — Big Data Architecture.

**Slides/imagens**:
- Página inicial do README.
- Estrutura de pastas do projeto.

---

## 2. Task — Objetivos Técnicos e Restrições (1 min)

**Fala sugerida**:
> "Os objetivos técnicos incluem: rede neural PyTorch para recomendação, baselines Scikit-Learn, pipeline DVC com pelo menos 3 stages, tracking e Model Registry no MLflow, containerização com Docker multi-stage, clean code com design patterns e testes automatizados."

**Restrições**:
- Funções com até 20 linhas.
- Type hints e docstrings Google style.
- Lock file versionado.
- Seeds fixadas.
- Variáveis de ambiente externalizadas.

**Slides/imagens**:
- Lista de requisitos do enunciado.
- `pyproject.toml` e `uv.lock`.

---

## 3. Action — Decisões de Arquitetura e Implementação (2 min)

### 3.1 Clean Code e Estrutura

- Estrutura modular: `src/recommender/{data,models,training,evaluation,api,registry,schemas,utils}`.
- Design patterns: `ModelFactory` (Factory) e `MetricStrategy` (Strategy).
- Linting com ruff e pre-commit hooks.

### 3.2 Ambiente e Dependências

- `pyproject.toml` com uv, dependências prod/dev separadas.
- `Pydantic Settings` para configuração via `.env`.
- Seeds centralizadas em `src/recommender/utils/seeds.py`.

### 3.3 Containerização e Versionamento

- Dockerfile multi-stage (builder + runtime, usuário não-root, entrypoint com ajuste de permissões).
- `docker-compose.yml` com serviços MLflow, train e API.
- DVC pipeline com 5 stages: `prepare → feature_eng → train → evaluate → register`.
- MLflow tracking local com fallback para SQLite.

### 3.4 Modelagem

- MLP PyTorch com embeddings de usuário e item.
- Baselines: Popular, Random e SVD.
- Métricas @K: Precision, Recall, NDCG, MAP, Hit Rate.

**Slides/imagens**:
- Diagrama Mermaid da arquitetura.
- Trecho do `dvc.yaml`.
- Terminal mostrando `uv run dvc repro`.

---

## 4. Result — Resultados, Trade-offs e Lições Aprendidas (1 min)

**Resultados**:
- SVD baseline superou MLP e outros baselines no MovieLens 100K.
- Métricas de destaque: NDCG@10 = 0.1475, Hit Rate@10 = 57%.
- Modelo promovido para Production no MLflow Model Registry.
- API FastAPI servindo recomendações via `POST /recommend`.
- Pipeline reproduzível localmente e via Docker Compose.
- 40 testes pytest passando.

**Trade-offs**:
- O MLP underfittou devido ao pequeno tamanho do dataset; SVD foi mais robusto.
- MLflow local é simples para o Tech Challenge, mas em produção deveria usar PostgreSQL + S3.

**Lições aprendidas**:
- A importância de fixar seeds e versionar dados desde o início.
- Design patterns facilitam testes e manutenção.
- Docker Compose exige atenção a permissões de volumes.

**Slides/imagens**:
- Tabela de métricas do Model Card.
- Screenshot da API respondendo `/recommend`.
- Terminal com `pytest` passando.

---

## Encerramento (30s)

- Resumo do que foi entregue.
- Link do repositório GitHub.
- Agradecimentos.

---

## Dicas de Gravação

1. Use um gravador de tela (OBS, QuickTime, ScreenFlow).
2. Grave a narração em ambiente silencioso.
3. Mostre o terminal executando comandos reais do projeto.
4. Mantenha o ritmo: ~1 minuto por seção do STAR.
5. Exporte em MP4, 1080p, com áudio claro.

## Comando Úteis para Demonstração no Vídeo

```bash
# Pipeline
uv run dvc repro

# Testes e lint
uv run pytest
uv run ruff check .

# API local
uv run uvicorn src.recommender.api.main:app --host 0.0.0.0 --port 8000

# Docker Compose
docker compose up --build

# Requisição de exemplo
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5}'
```
