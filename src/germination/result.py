"""Estruturas de dados do resultado do verificador de germinação."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class SeedStatus(str, Enum):
    GERMINATED = "germinated"
    NOT_GERMINATED = "not_germinated"
    INCONCLUSIVE = "inconclusive"


@dataclass
class SeedState:
    """Estado de uma semente detectada."""

    id: int
    status: SeedStatus
    reason: str
    centroid: Tuple[float, float]          # (x, y) na resolução de trabalho
    bbox: Tuple[int, int, int, int]        # (x, y, w, h)
    area: float
    length_px: float                       # eixo maior do retângulo mínimo
    protrusion_extent_px: float = 0.0
    protrusion_ratio: float = 0.0
    protrusion_area: int = 0
    shared_structure: bool = False
    root_evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status.value,
            "reason": self.reason,
            "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)],
            "bbox": list(self.bbox),
            "area": round(self.area, 1),
            "length_px": round(self.length_px, 2),
            "protrusion_extent_px": round(self.protrusion_extent_px, 2),
            "protrusion_ratio": round(self.protrusion_ratio, 3),
            "protrusion_area": int(self.protrusion_area),
            "shared_structure": self.shared_structure,
            "root_evidence": self.root_evidence,
        }


@dataclass
class GerminationResult:
    """Resultado completo para uma imagem."""

    assay_type: str
    seeds: List[SeedState]
    rejected_candidates: List[Dict[str, Any]]
    unassigned_structures: int
    scale: float                            # fator aplicado à imagem original
    intermediates: Dict[str, np.ndarray] = field(default_factory=dict)
    visualization: Optional[np.ndarray] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def _count(self, status: SeedStatus) -> int:
        return sum(1 for s in self.seeds if s.status == status)

    @property
    def germinated(self) -> int:
        return self._count(SeedStatus.GERMINATED)

    @property
    def not_germinated(self) -> int:
        return self._count(SeedStatus.NOT_GERMINATED)

    @property
    def inconclusive(self) -> int:
        return self._count(SeedStatus.INCONCLUSIVE)

    @property
    def total(self) -> int:
        return len(self.seeds)

    @property
    def germination_percent(self) -> Optional[float]:
        """G / (G + N) * 100 considerando apenas sementes classificadas com segurança.

        Retorna ``None`` quando não há nenhuma semente conclusiva.
        """
        conclusive = self.germinated + self.not_germinated
        if conclusive == 0:
            return None
        return 100.0 * self.germinated / conclusive

    @property
    def germination_percent_bounds(self) -> Optional[Tuple[float, float]]:
        """Intervalo [G/T, (G+I)/T] * 100: inconclusivas todas negativas / positivas."""
        if self.total == 0:
            return None
        low = 100.0 * self.germinated / self.total
        high = 100.0 * (self.germinated + self.inconclusive) / self.total
        return (low, high)

    def summary_dict(self) -> Dict[str, Any]:
        bounds = self.germination_percent_bounds
        pct = self.germination_percent
        return {
            "assay_type": self.assay_type,
            "germinated": self.germinated,
            "not_germinated": self.not_germinated,
            "inconclusive": self.inconclusive,
            "total": self.total,
            "germination_percent_conclusive": None if pct is None else round(pct, 2),
            "germination_percent_bounds": None if bounds is None else [round(b, 2) for b in bounds],
            "unassigned_structures": self.unassigned_structures,
            "rejected_candidates": len(self.rejected_candidates),
            "diagnostics": self.diagnostics,
            "warnings": self.warnings,
        }

    def to_dict(self) -> Dict[str, Any]:
        data = self.summary_dict()
        data["scale"] = self.scale
        data["seeds"] = [s.to_dict() for s in self.seeds]
        data["rejected"] = self.rejected_candidates
        return data

    def summary(self) -> str:
        d = self.summary_dict()
        pct = d["germination_percent_conclusive"]
        return (
            f"[{d['assay_type']}] germinadas={d['germinated']} "
            f"nao_germinadas={d['not_germinated']} inconclusivas={d['inconclusive']} "
            f"total={d['total']} | %G (conclusivas)={'n/d' if pct is None else f'{pct:.1f}%'} "
            f"faixa={d['germination_percent_bounds']} | estruturas sem semente={d['unassigned_structures']}"
        )
