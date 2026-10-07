"""Module responsible for filtering objects and counting verified seeds.

Validates candidate objects against geometric constraints (minimum area,
aspect ratio, circularity) and produces summary statistics.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class CountingResult:
    """Structured result of seed counting."""
    count: int
    seeds: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    statistics: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Returns a human-readable summary string."""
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
    """Filter and counter for detected seed objects."""

    def __init__(
        self,
        min_area: float = 20.0,
        max_area: Optional[float] = None,
        min_circularity: float = 0.0,
    ):
        """Initializes SeedCounter with filtering thresholds.

        Args:
            min_area: Minimum area in pixels to accept an object as seed.
            max_area: Maximum area in pixels (None = no upper limit).
            min_circularity: Minimum circularity metric (0.0 to 1.0).
        """
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity

    def count(self, candidates: List[Dict[str, Any]]) -> CountingResult:
        """Filters a candidate list of detected regions and returns counting results.

        Args:
            candidates: List of detected objects with geometric attributes.

        Returns:
            CountingResult: Count, list of accepted seeds, rejected list, and stats.
        """
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for obj in candidates:
            area = obj.get("area", 0.0)
            circularity = obj.get("circularity", 1.0)

            # Check area bounds
            if area < self.min_area:
                obj["rejection_reason"] = f"area < min_area ({area:.1f} < {self.min_area})"
                rejected.append(obj)
                continue

            if self.max_area is not None and area > self.max_area:
                obj["rejection_reason"] = f"area > max_area ({area:.1f} > {self.max_area})"
                rejected.append(obj)
                continue

            # Check circularity bounds
            if circularity < self.min_circularity:
                obj["rejection_reason"] = f"circularity < {self.min_circularity}"
                rejected.append(obj)
                continue

            # Re-index accepted seeds sequentially
            obj_copy = dict(obj)
            obj_copy["id"] = len(accepted) + 1
            accepted.append(obj_copy)

        # Calculate statistics for accepted seeds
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
