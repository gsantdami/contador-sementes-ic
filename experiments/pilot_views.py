"""Três medições fotométricas da mesma foto, em coordenadas idênticas."""

import cv2
import numpy as np

from experiments.pilot_vision import measure_candidates, measure_clean_radicle


def append_view(groups, candidates):
    """Liga cada centro a no máximo uma detecção por versão da foto."""
    pairs = sorted(
        (np.hypot(group["x"] - c["x"], group["y"] - c["y"]), i, j)
        for i, group in enumerate(groups) for j, c in enumerate(candidates)
    )
    used_groups, used_candidates = set(), set()
    for distance, i, j in pairs:
        if distance >= 12:  # pixels na resolução comum (lado maior de 1280 px)
            break
        if i in used_groups or j in used_candidates:
            continue
        groups[i]["views"].append(candidates[j])
        used_groups.add(i)
        used_candidates.add(j)
    for j, c in enumerate(candidates):
        if j not in used_candidates:
            groups.append(dict(x=c["x"], y=c["y"], edge=c["edge"], views=[c]))


def measure_views(image, roi_mask=None, *, clean_radicle=False, include_clahe=True):
    groups = []
    append_view(groups, measure_candidates(image, roi_mask=roi_mask))

    blurred = cv2.GaussianBlur(image, (0, 0), 2.2)
    sharpened = cv2.addWeighted(image, 1.8, blurred, -.8, 0)
    append_view(groups, measure_candidates(sharpened, roi_mask=roi_mask))

    if include_clahe:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lightness = lab[:, :, 0]
        enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lightness)
        lab[:, :, 0] = cv2.addWeighted(lightness, .3, enhanced, .7, 0)
        append_view(groups, measure_candidates(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), roi_mask=roi_mask))
    if clean_radicle:
        measure_clean_radicle(image, groups, roi_mask=roi_mask)
    return groups
