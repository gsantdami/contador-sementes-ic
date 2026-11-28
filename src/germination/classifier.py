"""Classifica a germinação de cada semente pela estrutura ligada a ela."""

from src.germination.config import GermitestConfig
from src.germination.result import SeedStatus
from src.germination.seeds import SeedCandidate
from src.germination.structures import Protrusion


def classify_seed(seed: SeedCandidate, prot: Protrusion, near_border: bool, cfg: GermitestConfig, evidence=None):
    """Devolve o estado de germinação, o motivo e o comprimento relativo da estrutura."""
    if getattr(seed, "is_seedling", False):
        ratio = (evidence["geodesic_px"] if evidence else prot.extent_px) / max(seed.length_px, 1.)
        if near_border and seed.area < 400:
            return SeedStatus.INCONCLUSIVE, "near_roi_border_or_excluded_object", ratio
        return SeedStatus.GERMINATED, "developed_seedling", ratio

    length = evidence["geodesic_px"] if evidence is not None else prot.extent_px
    if evidence is not None and prot.extent_px < cfg.germinated_min_extent_px:
        length = min(length, prot.extent_px)
    ratio = length / max(seed.length_px, 1.0)

    if seed.possible_cluster:
        return SeedStatus.INCONCLUSIVE, "possible_seed_cluster", ratio
    if prot.area > cfg.max_protrusion_area_ratio * seed.area:
        return SeedStatus.INCONCLUSIVE, "structure_too_large_for_seed", ratio

    visible = ratio >= cfg.germinated_min_ratio and length >= cfg.germinated_min_extent_px
    absent = ratio <= cfg.not_germinated_max_ratio

    if visible:
        if prot.shared:
            return SeedStatus.INCONCLUSIVE, "structure_shared_with_other_seed", ratio
        return SeedStatus.GERMINATED, "visible_protrusion", ratio
    if near_border:
        return SeedStatus.INCONCLUSIVE, "near_roi_border_or_excluded_object", ratio
    if evidence and (evidence["broad_component"] or evidence["ellipse_excess"] > cfg.ellipse_excess_limit):
        return SeedStatus.INCONCLUSIVE, "uncertain_shape_or_contact", ratio
    if absent:
        return SeedStatus.NOT_GERMINATED, "no_visible_protrusion", ratio
    return SeedStatus.INCONCLUSIVE, "ambiguous_protrusion_length", ratio
