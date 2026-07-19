# Dockerfile multi-stage para o sistema de recomendação.

# Stage builder: instala dependências e o pacote no ambiente virtual.
FROM python:3.12-slim AS builder

WORKDIR /app

# Instala ferramentas de build mínimas e o uv.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

# Copia apenas os metadados primeiro para aproveitar o cache de camadas.
COPY pyproject.toml uv.lock README.md ./

# Instala somente as dependências de produção (torch CPU-only em Linux).
RUN uv sync --no-dev --locked --no-install-project

# Copia o código e instala o pacote no ambiente virtual.
COPY src ./src
RUN uv sync --no-dev --locked

# Stage runtime: imagem enxuta contendo apenas o necessário para execução.
FROM python:3.12-slim AS runtime

# Cria usuário não-root e instala o uv (usado pelo serviço de treino).
RUN groupadd -r appuser && useradd -m -r -g appuser appuser \
    && pip install --no-cache-dir uv

WORKDIR /app

# Copia o ambiente virtual do builder.
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_CACHE_DIR=/home/appuser/.cache/uv

# Copia configuração do DVC, pipeline, configs, entrypoint e código-fonte.
COPY --chown=appuser:appuser .dvc/config ./.dvc/config
COPY --chown=appuser:appuser .dvcignore dvc.yaml dvc.lock pyproject.toml uv.lock README.md ./
COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser infra/docker/entrypoint.sh /app/entrypoint.sh

# DVC roda sem SCM dentro do container (não há repositório git na imagem).
RUN chmod +x /app/entrypoint.sh \
    && sed -i '0,/\[core\]/s//[core]\n    no_scm = true/' .dvc/config

# Diretórios de trabalho graváveis pelo usuário não-root.
RUN mkdir -p /app/data /app/models /app/metrics /app/mlruns \
    && chown -R appuser:appuser /app /home/appuser

# Executa como usuário não-root.
USER appuser

# Expõe a porta padrão da API.
EXPOSE 8000

# Entrypoint cobre o caso de execução como root (ajusta permissões de volumes).
ENTRYPOINT ["/app/entrypoint.sh"]

# Comando padrão: servir a API FastAPI.
CMD ["python", "-m", "uvicorn", "recommender.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
