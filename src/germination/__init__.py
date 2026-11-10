"""Verificador de germinação (módulo independente do contador de sementes).

Este pacote NÃO importa nem altera o pipeline do contador (``src.pipeline``).
O pipeline ativo é ``pipelines.germitest`` para papel germitest.

Critério experimental adotado (informado pelo usuário em 2026-11-09):
    "Semente germinada = protrusão visível de radícula (qualquer estrutura
    saindo da semente)."
"""

from src.germination.config import GermitestConfig
from src.germination.result import GerminationResult, SeedState, SeedStatus

__all__ = ["GermitestConfig", "GerminationResult", "SeedState", "SeedStatus"]
