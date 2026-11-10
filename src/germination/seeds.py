"""Detecção do núcleo (corpo) das sementes.

A semente é detectada pelo seu corpo compacto. Radículas são estruturas
finas que, em geral, não passam no limiar forte de escurecimento ('dark') ou
são removidas pela abertura morfológica ('chromatic'). Assim, o núcleo da
semente pode ser comparado com as estruturas anexadas a ele.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from src.germination.color import DifferenceMaps
from src.germination.roi import _disk, fill_holes


@dataclass
class SeedCandidate:
    label: int
    area: float
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    length_px: float
    width_px: float
    solidity: float
    possible_cluster: bool = False


def seed_candidate_mask(
    maps: DifferenceMaps,
    roi: np.ndarray,
    exclusion: np.ndarray,
    mode: str,
    dark_threshold: float,
    chroma_threshold: float,
    chroma_open_px: int,
) -> np.ndarray:
    if mode == "dark":
        cand = (maps.darkness > dark_threshold).astype(np.uint8) * 255
    elif mode == "chromatic":
        # EXPERIMENTAL: sementes claras/amareladas (ex.: pepino). A abertura
        # com disco remove estruturas mais finas que a semente (radículas).
        cand = (maps.chroma > chroma_threshold).astype(np.uint8) * 255
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _disk(max(1, chroma_open_px // 2)))
    else:
        raise ValueError(f"seed_mode inválido: {mode!r} (use 'dark' ou 'chromatic')")
    cand[roi == 0] = 0
    cand[exclusion > 0] = 0
    # Fechamento pequeno + preenchimento: reflexos internos da semente.
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _disk(1))
    cand = fill_holes(cand)
    return cand


def _shape_features(component: np.ndarray) -> Tuple[float, float, float]:
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(cnt)
    length, width = max(w, h), max(1.0, min(w, h))
    area = cv2.contourArea(cnt)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    solidity = area / hull_area if hull_area > 0 else 1.0
    return float(max(length, 1.0)), float(width), float(solidity)


def detect_seed_cores(
    candidate_mask: np.ndarray,
    min_area: int,
    max_area: int,
    max_aspect: float,
    min_solidity: float,
    cluster_area_ratio: float,
) -> Tuple[np.ndarray, List[SeedCandidate], List[Dict[str, Any]]]:
    """Filtra os componentes candidatos por área e forma.

    Retorna (imagem de rótulos das sementes aceitas, sementes, rejeitados).
    Os rótulos da imagem coincidem com ``SeedCandidate.label`` (1..N).
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)
    seed_labels = np.zeros(labels.shape, np.int32)
    seeds: List[SeedCandidate] = []
    rejected: List[Dict[str, Any]] = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(v) for v in stats[i, :4])
        info = {"centroid": [round(float(cents[i][0]), 1), round(float(cents[i][1]), 1)], "area": area}
        if area < min_area:
            continue  # ruído: não registrado individualmente (muitos pontos)
        if area > max_area:
            rejected.append({**info, "reason": "area_above_max"})
            continue
        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        length, width, solidity = _shape_features(comp)
        aspect = length / width
        if aspect > max_aspect:
            rejected.append({**info, "reason": f"aspect_{aspect:.1f}_above_max"})
            continue
        if solidity < min_solidity:
            rejected.append({**info, "reason": f"solidity_{solidity:.2f}_below_min"})
            continue
        label = len(seeds) + 1
        seed_labels[labels == i] = label
        seeds.append(SeedCandidate(label, area, (float(cents[i][0]), float(cents[i][1])),
                                   (x, y, w, h), length, width, solidity))

    if seeds:
        median_area = float(np.median([s.area for s in seeds]))
        for s in seeds:
            s.possible_cluster = len(seeds) >= 3 and s.area > cluster_area_ratio * median_area
    return seed_labels, seeds, rejected
