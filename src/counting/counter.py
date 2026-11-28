"""Filtra as regiões pela forma e calcula a contagem de sementes."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class CountingResult:
    count: int
    seeds: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    statistics: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Resume o resultado da contagem."""
        lines = [
            f"Total seeds detected: {self.count}",
            f"Filtered noise/artifacts: {len(self.rejected)}",
        ]
        if self.count > 0 and self.statistics:
            lines.extend([
                f"Area - Mean: {self.statistics.get('mean_area', 0.0):.1f} px",
                f"Area - Min: {self.statistics.get('min_area', 0.0):.1f} px, Max: {self.statistics.get('max_area', 0.0):.1f} px",
                f"Area - Std: {self.statistics.get('std_area', 0.0):.1f} px",
            ])
        return "\n".join(lines)


class SeedCounter:

    def __init__(
        self,
        min_area: float = 20.0,
        max_area: Optional[float] = None,
        min_circularity: float = 0.0,
    ):
        """Define os limites usados para filtrar as sementes."""
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity

    def count(self, candidates: List[Dict[str, Any]]) -> CountingResult:
        """Filtra as regiões detectadas e devolve o resultado da contagem."""
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for obj in candidates:
            area = obj.get("area", 0.0)
            circularity = obj.get("circularity", 1.0)

            if area < self.min_area:
                obj["rejection_reason"] = f"area < min_area ({area:.1f} < {self.min_area})"
                rejected.append(obj)
                continue

            if self.max_area is not None and area > self.max_area:
                obj["rejection_reason"] = f"area > max_area ({area:.1f} > {self.max_area})"
                rejected.append(obj)
                continue

            if circularity < self.min_circularity:
                obj["rejection_reason"] = f"circularity < {self.min_circularity}"
                rejected.append(obj)
                continue

            obj_copy = dict(obj)
            obj_copy["id"] = len(accepted) + 1
            accepted.append(obj_copy)

        stats: Dict[str, float] = {}
        if accepted:
            areas = [s.get("area", 0.0) for s in accepted]
            stats["mean_area"] = float(np.mean(areas))
            stats["min_area"] = float(np.min(areas))
            stats["max_area"] = float(np.max(areas))
            stats["std_area"] = float(np.std(areas))

        return CountingResult(
            count=len(accepted),
            seeds=accepted,
            rejected=rejected,
            statistics=stats,
        )
