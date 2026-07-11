"""Valida se as configurações obrigatórias do projeto estão carregadas."""

from __future__ import annotations

import sys

from pydantic import ValidationError


def report_validation_error(exc: ValidationError) -> None:
    """Imprime um resumo amigável dos campos ausentes ou inválidos.

    Args:
        exc: Erro de validação levantado pelo Pydantic Settings.
    """
    print("Configurações ausentes ou inválidas:")
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"])
        print(f"  - {field}: {error['msg']}")
    print()
    print("Copie .env.example para .env e preencha os valores faltantes:")
    print("  cp .env.example .env")


def main() -> int:
    """Orquestra a validação das configurações obrigatórias.

    Returns:
        0 se todas as configurações estão carregadas; 1 caso contrário.
    """
    try:
        from recommender.utils.config import settings
    except ValidationError as exc:
        report_validation_error(exc)
        return 1

    required = list(type(settings).model_fields)
    missing = [
        field for field in required if getattr(settings, field, None) in (None, "")
    ]

    if missing:
        print("Configurações ausentes ou vazias:")
        for field in missing:
            print(f"  - {field}")
        return 1

    print(f"Todas as {len(required)} configurações estão carregadas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
