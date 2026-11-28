"""Mede as estruturas que se estendem para fora de cada semente."""

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

from src.germination.color import DifferenceMaps


@dataclass
class Protrusion:
    extent_px: float
    area: int
    shared: bool


def build_structure_mask(
    maps: DifferenceMaps,
    roi: np.ndarray,
    exclusion: np.ndarray,
    chroma_threshold: float,
    dark_threshold: float,
    min_area: int,
) -> np.ndarray:
    mask = ((maps.chroma > chroma_threshold) | (maps.darkness > dark_threshold)).astype(np.uint8) * 255
    mask[roi == 0] = 0
    mask[exclusion > 0] = 0
    if min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
        small = small[small > 0]
        if small.size:
            mask[np.isin(labels, small)] = 0
    return mask


def measure_protrusions(
    seed_labels: np.ndarray,
    n_seeds: int,
    structure_mask: np.ndarray,
    guard_px: int,
    orphan_min_area: int,
) -> Tuple[Dict[int, Protrusion], np.ndarray, int]:
    """Mede quanto a estrutura ligada a cada semente se estende além do corpo."""
    seed_mask = seed_labels > 0
    union = ((structure_mask > 0) | seed_mask).astype(np.uint8)
    n_comp, comp = cv2.connectedComponents(union, connectivity=8)

    comp_of_seed = np.zeros(n_seeds + 1, np.int32)
    seeds_per_comp = np.zeros(n_comp, np.int32)
    if n_seeds:
        ys, xs = np.nonzero(seed_mask)
        lab = seed_labels[ys, xs]
        comp_of_seed[lab] = comp[ys, xs]
        uniq = np.unique(comp_of_seed[1:])
        for c in uniq:
            seeds_per_comp[c] = int(np.sum(comp_of_seed[1:] == c))

    comp_area = np.bincount(comp.ravel(), minlength=n_comp)
    orphans = int(np.sum((seeds_per_comp[1:] == 0) & (comp_area[1:] >= orphan_min_area)))

    owner_img = np.zeros(seed_labels.shape, np.int32)
    result: Dict[int, Protrusion] = {}
    if n_seeds == 0:
        return result, owner_img, orphans

    src = np.where(seed_mask, 0, 255).astype(np.uint8)
    dist, nearest = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(nearest.max()) + 1, np.int32)
    lut[nearest[ys, xs]] = seed_labels[ys, xs]
    owner = lut[nearest]

    valid = (structure_mask > 0) & ~seed_mask & (dist > guard_px) & (owner > 0)
    valid &= comp_of_seed[owner] == comp
    owner_img[valid] = owner[valid]

    areas = np.bincount(owner[valid], minlength=n_seeds + 1)
    extents = np.zeros(n_seeds + 1, np.float32)
    np.maximum.at(extents, owner[valid], dist[valid])
    for s in range(1, n_seeds + 1):
        result[s] = Protrusion(
            extent_px=float(extents[s]),
            area=int(areas[s]),
            shared=bool(seeds_per_comp[comp_of_seed[s]] > 1),
        )
    return result, owner_img, orphans
