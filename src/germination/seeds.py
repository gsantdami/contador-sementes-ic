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
    is_seedling: bool = False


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


def detect_unified_seeds(
    maps: DifferenceMaps,
    roi: np.ndarray,
    exclusion: np.ndarray,
    cfg: Any,
    bgr: np.ndarray = None,
) -> Tuple[np.ndarray, List[SeedCandidate], List[Dict[str, Any]], np.ndarray, np.ndarray, str]:
    """Combina detecção de núcleos escuros, plântulas verdes desenvolvidas e sementes cromáticas.

    Separa a semente da radícula usando o princípio físico de que a radícula é mais
    clara (maior L* / lightness) e mais fina que o núcleo da semente ou cotilédone.

    Retorna ``(seed_labels, seeds, rejected, candidate_mask, shaved_mask, mode_used)``.
    """
    if cfg.seed_mode not in ("auto", "dark", "chromatic"):
        raise ValueError(f"seed_mode inválido: {cfg.seed_mode!r}")

    if cfg.seed_mode == "chromatic":
        cand_chr = seed_candidate_mask(
            maps, roi, exclusion, "chromatic",
            cfg.seed_dark_threshold, cfg.seed_chroma_threshold, cfg.seed_chroma_open_px,
        )
        sl, seeds, rej = detect_seed_cores(
            cand_chr, cfg.min_seed_area, cfg.max_seed_area,
            cfg.max_seed_aspect, cfg.min_seed_solidity, cfg.cluster_area_ratio,
        )
        return sl, seeds, rej, cand_chr, np.zeros_like(roi), "chromatic"

    valid = (roi > 0) & (exclusion == 0)
    shaved_mask = np.zeros(roi.shape, np.uint8)
    L_full = (
        cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[..., 0]
        if bgr is not None
        else maps.background_l - maps.darkness + maps.lightness
    )

    # 1. Núcleos escuros (com separação de apêndices finos escuros fundidos ao corpo)
    cand_dark = seed_candidate_mask(
        maps, roi, exclusion, "dark",
        cfg.seed_dark_threshold, cfg.seed_chroma_threshold, cfg.seed_chroma_open_px,
    )
    # Recupera sementes marrom-escuras compactas que possuam radícula clara adjacente
    brown_cand = ((maps.darkness > 17.0) & (maps.chroma > 6.5) & valid).astype(np.uint8) * 255
    brown_cand = cv2.morphologyEx(brown_cand, cv2.MORPH_OPEN, _disk(1))
    brown_cand = cv2.morphologyEx(brown_cand, cv2.MORPH_CLOSE, _disk(1))
    nb, blb, bst, _ = cv2.connectedComponentsWithStats(brown_cand, connectivity=8)
    bright_near = cv2.dilate(((maps.lightness > 3.8) & valid).astype(np.uint8) * 255, _disk(3)) > 0
    for bi in range(1, nb):
        ba = bst[bi, cv2.CC_STAT_AREA]
        if 18 <= ba <= 90:
            bmask = blb == bi
            if not np.any(cand_dark[bmask] > 0) and np.count_nonzero(bmask & bright_near) >= 4:
                bx, by, bw, bh = bst[bi, :4]
                blen, bwid, bsol = _shape_features((bmask[by:by + bh, bx:bx + bw]).astype(np.uint8) * 255)
                if bsol >= 0.72 and blen / bwid <= 3.0:
                    cand_dark[bmask] = 255

    n, labels, stats, cents = cv2.connectedComponentsWithStats(cand_dark, connectivity=8)
    seed_labels = np.zeros(labels.shape, np.int32)
    seeds: List[SeedCandidate] = []
    rejected: List[Dict[str, Any]] = []

    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(v) for v in stats[i, :4])
        info = {"centroid": [round(float(cents[i][0]), 1), round(float(cents[i][1]), 1)], "area": area}
        if area < cfg.min_seed_area:
            continue
        if area > cfg.max_seed_area:
            rejected.append({**info, "reason": "area_above_max"})
            continue
        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        length, width, solidity = _shape_features(comp)
        aspect = length / width
        if (
            aspect > cfg.max_seed_aspect
            or solidity < cfg.min_seed_solidity
            or (area >= 50 and (solidity < 0.82 or aspect > 1.80))
        ):
            rad = 3 if area >= 75 else 2
            opened = cv2.morphologyEx(comp, cv2.MORPH_OPEN, _disk(rad))
            no, olab, ostats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            if no > 1:
                best_j = 1 + int(np.argmax(ostats[1:, cv2.CC_STAT_AREA]))
                if ostats[best_j, cv2.CC_STAT_AREA] >= cfg.min_seed_area:
                    shaved_area = area - float(ostats[best_j, cv2.CC_STAT_AREA])
                    if aspect > cfg.max_seed_aspect or solidity < cfg.min_seed_solidity or shaved_area >= 0.22 * area:
                        peeled = (olab == best_j).astype(np.uint8) * 255
                        shaved_mask[y:y + h, x:x + w][(comp > 0) & (peeled == 0)] = 255
                        comp = peeled
                        area = float(ostats[best_j, cv2.CC_STAT_AREA])
                        length, width, solidity = _shape_features(comp)
                        aspect = length / width
        if aspect > cfg.max_seed_aspect:
            rejected.append({**info, "reason": f"aspect_{aspect:.1f}_above_max"})
            continue
        if solidity < cfg.min_seed_solidity:
            rejected.append({**info, "reason": f"solidity_{solidity:.2f}_below_min"})
            continue
        ys, xs = np.nonzero(comp)
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        cx = float(x + xs.mean())
        cy = float(y + ys.mean())
        label = len(seeds) + 1
        seed_labels[y:y + h, x:x + w][comp > 0] = label
        seeds.append(
            SeedCandidate(label, area, (cx, cy), (x + bx0, y + by0, bx1 - bx0, by1 - by0), length, width, solidity)
        )

    if seeds:
        median_area = float(np.median([s.area for s in seeds]))
        for s in seeds:
            s.possible_cluster = len(seeds) >= 3 and s.area > cfg.cluster_area_ratio * median_area

    if cfg.seed_mode == "dark":
        return seed_labels, seeds, rejected, cand_dark, shaved_mask, "dark"

    # Estruturas já conectadas a núcleos escuros substanciais (evita que cascas minúsculas bloqueiem plântulas)
    large_dark_mask = np.isin(seed_labels, [s.label for s in seeds if s.area >= 45])
    struct_union = cv2.morphologyEx(
        (((maps.chroma > 8.5) | (maps.darkness > 12.0)) & valid).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE, _disk(5),
    )
    _, s_lab = cv2.connectedComponents(struct_union)
    touched = set(np.unique(s_lab[large_dark_mask])) - {0}
    dark_occupied = np.isin(s_lab, list(touched)) | (
        cv2.dilate((seed_labels > 0).astype(np.uint8) * 255, _disk(8)) > 0
    )

    # 2. Plântulas desenvolvidas com cotilédones verdes/amarelados (raio moderado para não fundir plantas vizinhas)
    max_dark_area = max((s.area for s in seeds), default=0.0)
    if maps.yellowness is not None and maps.greenness is not None:
        yg = ((maps.yellowness > 14.0) & (maps.greenness > 5.0) & valid & (~dark_occupied)).astype(np.uint8) * 255
        yg = cv2.morphologyEx(yg, cv2.MORPH_OPEN, _disk(2))
        yg = cv2.morphologyEx(yg, cv2.MORPH_CLOSE, _disk(18))
        ny, ylab, ystats, ycents = cv2.connectedComponentsWithStats(yg, connectivity=8)
        y_idx = [i for i in range(1, ny) if ystats[i, cv2.CC_STAT_AREA] >= 100]
    else:
        yg = np.zeros_like(roi)
        y_idx = []

    added_chr = False
    if len(y_idx) >= 3 and len(seeds) <= 1 and max_dark_area < 150.0:
        seeds.clear()
        seed_labels.fill(0)
        body = cv2.morphologyEx(((maps.chroma > 9.0) & valid).astype(np.uint8) * 255, cv2.MORPH_CLOSE, _disk(6))
        _, blab = cv2.connectedComponents(body)
        parent = {i: i for i in y_idx}

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for a in y_idx:
            for b in y_idx:
                if a < b and np.hypot(ycents[a][0] - ycents[b][0], ycents[a][1] - ycents[b][1]) <= 95:
                    ba = set(np.unique(blab[ylab == a])) - {0}
                    bb = set(np.unique(blab[ylab == b])) - {0}
                    if ba & bb:
                        parent[find(b)] = find(a)
        groups: Dict[int, List[int]] = {}
        for i in y_idx:
            groups.setdefault(find(i), []).append(i)
        for members in groups.values():
            comp_mask = np.isin(ylab, members)
            ys, xs = np.nonzero(comp_mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            sub = comp_mask[y0:y1, x0:x1].astype(np.uint8) * 255
            length, width, solidity = _shape_features(sub)
            area = float(comp_mask.sum())
            label = len(seeds) + 1
            seed_labels[comp_mask] = label
            seeds.append(
                SeedCandidate(
                    label, area, (float(xs.mean()), float(ys.mean())),
                    (x0, y0, x1 - x0, y1 - y0), max(length, 25.0), width, solidity,
                    possible_cluster=False, is_seedling=True,
                )
            )
            added_chr = True
        mode_used = "chromatic" if not (cand_dark > 0).any() else "dark+chromatic"
        return seed_labels, seeds, rejected, cv2.bitwise_or(cand_dark, yg), shaved_mask, mode_used

    # 3. Sementes cromáticas claras (ex.: pepino) ou plântulas amareladas sem tegumento (ex.: alface 21d)
    median_dark = float(np.median([s.area for s in seeds])) if seeds else 0.0
    if not seeds:
        cand_chr = seed_candidate_mask(
            maps, roi, exclusion, "chromatic",
            cfg.seed_dark_threshold, cfg.seed_chroma_threshold, cfg.seed_chroma_open_px,
        )
    elif median_dark < 160.0 and maps.yellowness is not None:
        yellow_seedling = (maps.yellowness > 10.8) & (maps.chroma > 12.0) & (maps.darkness < 22.0)
        cand_chr = (yellow_seedling & valid & (~dark_occupied)).astype(np.uint8) * 255
        cand_chr = cv2.morphologyEx(cand_chr, cv2.MORPH_OPEN, _disk(1))
        cand_chr = cv2.morphologyEx(cand_chr, cv2.MORPH_CLOSE, _disk(6))
    else:
        cand_chr = np.zeros_like(cand_dark)

    stalk_mask = cv2.morphologyEx(
        (((maps.chroma > 4.8) | (maps.lightness > 2.2)) & valid).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE, _disk(3),
    )
    _, st_lab = cv2.connectedComponents(stalk_mask)

    has_dark = bool(seeds)
    nc, clab, cstats, ccents = cv2.connectedComponentsWithStats(cand_chr, connectivity=8)
    for i in range(1, nc):
        area = float(cstats[i, cv2.CC_STAT_AREA])
        min_a = 45 if has_dark else cfg.min_seed_area
        if area < min_a or area > cfg.max_seed_area:
            continue
        x, y, w, h = (int(v) for v in cstats[i, :4])
        comp = (clab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        length, width, solidity = _shape_features(comp)
        is_shed_seedling = False
        if not has_dark:
            if length / width > cfg.max_seed_aspect or solidity < cfg.min_seed_solidity:
                continue
        else:
            if length < 14.0:
                continue
            # Cotilédone amarelo com hipocótilo/radícula mais clara (L_radicula > L_cotiledone)
            full_comp = clab == i
            cot_L = float(np.percentile(L_full[full_comp], 35))
            dil_c = cv2.dilate(full_comp.astype(np.uint8) * 255, _disk(4)) > 0
            s_ids = set(np.unique(st_lab[dil_c])) - {0}
            attached_stalk = np.isin(st_lab, list(s_ids)) & (~full_comp)
            brighter_rad_px = int(np.count_nonzero((full_comp | attached_stalk) & (L_full > cot_L + 2.0)))
            if area >= 150 and length >= 20.0 and brighter_rad_px >= 35:
                is_shed_seedling = True
        label = len(seeds) + 1
        seed_labels[clab == i] = label
        seeds.append(
            SeedCandidate(
                label, area, (float(ccents[i][0]), float(ccents[i][1])),
                (x, y, w, h), length, width, solidity,
                possible_cluster=False, is_seedling=is_shed_seedling,
            )
        )
        added_chr = True

    # 4. Sementes claras acromáticas: impede que uma radícula clara conectada a uma semente
    # já detectada (L_radicula > L_semente) seja promovida a uma segunda semente!
    rad_bridge = cv2.morphologyEx(
        (((maps.chroma > 5.0) | (maps.lightness > 2.5)) & valid).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE, _disk(3),
    )
    _, rb_lab = cv2.connectedComponents(rad_bridge)
    seed_rb = set(np.unique(rb_lab[seed_labels > 0])) - {0}
    attached_rad_zone = np.isin(rb_lab, list(seed_rb)) | (
        cv2.dilate((seed_labels > 0).astype(np.uint8) * 255, _disk(16)) > 0
    )

    available = valid & (~dark_occupied) & (~attached_rad_zone)
    pale = ((maps.lightness > 5.0) & available).astype(np.uint8) * 255
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, _disk(3))
    pale_labels, pale_seeds, _ = detect_seed_cores(
        pale, max(40, cfg.min_seed_area), cfg.max_seed_area,
        min(3.5, cfg.max_seed_aspect), max(.86, cfg.min_seed_solidity), cfg.cluster_area_ratio)
    offset = len(seeds)
    pale_core = pale_labels > 0
    seed_labels[pale_core] = pale_labels[pale_core] + offset
    for seed in pale_seeds:
        seed.label += offset
    seeds.extend(pale_seeds)

    mode_used = "chromatic" if (added_chr and not (cand_dark > 0).any()) else ("dark+chromatic" if added_chr else "dark")
    if pale_seeds:
        mode_used += "+pale"
    return seed_labels, seeds, rejected, cand_dark | cand_chr | pale, shaved_mask, mode_used
