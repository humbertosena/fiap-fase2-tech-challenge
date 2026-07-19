#!/bin/bash
set -e

# Ajusta permissões de volumes compartilhados quando executado como root,
# depois delega a execução ao usuário não-root appuser.
# Falhas em volumes read-only são silenciosamente ignoradas.

if [ "$(id -u)" = "0" ]; then
    mkdir -p /app/mlruns /app/data /app/models /app/metrics
    chown -R appuser:appuser /app/mlruns /app/data /app/models /app/metrics /home/appuser 2>/dev/null || true
    exec runuser -u appuser -- "$@"
fi

exec "$@"
