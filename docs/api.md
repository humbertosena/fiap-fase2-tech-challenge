# Documentação da API — FIAP Fase 2 Recommender

## Visão geral

A API REST é construída com **FastAPI** e expõe endpoints para health check, readiness e recomendação personalizada. A inferência utiliza o modelo registrado em produção no **MLflow Model Registry**.

- **URL base**: `http://localhost:8000`
- **Docs interativos**: `http://localhost:8000/docs`
- **OpenAPI schema**: `http://localhost:8000/openapi.json`

---

## Endpoints

### `GET /health`

Verifica se a API está respondendo.

**Response `200 OK`**

```json
{
  "status": "ok",
  "timestamp": "2026-07-11T23:49:08.617000+00:00"
}
```

---

### `GET /ready`

Verifica se a API está pronta para servir recomendações (arquivo `production_version.txt` e modelo carregáveis).

**Response `200 OK`**

```json
{
  "status": "ready",
  "timestamp": "2026-07-11T23:49:08.617000+00:00",
  "model": "fiap-fase2-recommender"
}
```

**Response `503 Service Unavailable`**

```json
{
  "detail": "Modelo de produção não disponível"
}
```

---

### `POST /recommend`

Gera recomendações personalizadas para um usuário.

#### Request body

```json
{
  "user_id": 1,
  "top_k": 10,
  "exclude_seen": true
}
```

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `user_id` | int | sim | ID do usuário (≥ 1). |
| `top_k` | int | não | Número de recomendações. Padrão: `10`. Mín: `1`, Máx: `100`. |
| `exclude_seen` | bool | não | Se exclui itens já vistos no treino. Padrão: `true`. |

#### Response `200 OK`

```json
{
  "user_id": 1,
  "recommendations": [
    {"item_id": 50, "score": 10.0},
    {"item_id": 180, "score": 9.0},
    {"item_id": 258, "score": 8.0}
  ],
  "model_version": "1",
  "model_name": "fiap-fase2-recommender"
}
```

#### Response `422 Unprocessable Entity`

```json
{
  "detail": "..."
}
```

#### Response `500 Internal Server Error`

```json
{
  "detail": "Erro interno do servidor."
}
```

---

## Schemas

Os contratos de dados são definidos com **Pydantic** em `src/recommender/schemas/recommendation.py`:

- `RecommendationRequest`
- `RecommendationResponse`
- `ItemScore`
- `HealthResponse`
- `ErrorResponse`

---

## Rate Limiting

A API utiliza `slowapi` para limitar requisições por endereço remoto:

- `/health`: 60/minuto
- `/ready`: 30/minuto
- `/recommend`: 30/minuto

---

## Executando localmente

```bash
uv run uvicorn recommender.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Exemplo com curl

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5, "exclude_seen": true}'
```
