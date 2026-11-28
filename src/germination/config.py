"""Define os parâmetros usados na análise de germinação."""

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass
class GermitestConfig:

    working_max_dimension: int = 1280

    background_kernel: int = 61

    paper_max_saturation: int = 55
    paper_min_value: int = 110
    paper_close_px: int = 25
    paper_margin_px: int = 12

    bright_object_lightness: float = 22.0
    bright_object_min_area: int = 1500
    exclusion_dilate_px: int = 9

    seed_mode: str = "auto"
    seed_dark_threshold: float = 24.0
    seed_chroma_threshold: float = 16.0
    seed_chroma_open_px: int = 5
    min_seed_area: int = 15
    max_seed_area: int = 1500
    max_seed_aspect: float = 4.5
    min_seed_solidity: float = 0.55
    cluster_area_ratio: float = 2.2

    structure_chroma_threshold: float = 9.0
    structure_dark_threshold: float = 18.0
    structure_dark_threshold_chromatic: float = 5.0
    structure_min_area: int = 8
    seed_guard_px: int = 2

    germinated_min_ratio: float = 0.34
    not_germinated_max_ratio: float = 0.22
    germinated_min_extent_px: float = 5.0
    max_protrusion_area_ratio: float = 4.5
    border_guard_px: int = 4

    orphan_min_area: int = 120

    root_scales: tuple = (1.2, 2.5, 4.0)
    root_weak: float = 1.8
    root_strong: float = 3.2
    root_radius_ratio: float = 1.6
    root_guard_ratio: float = 0.05
    root_width_ratio: float = 0.65
    ellipse_excess_limit: float = 0.22

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
