"""Rastreamento de cristas claras ou cromáticas ligadas ao corpo da semente."""

from heapq import heappop, heappush
from math import hypot

import cv2
import numpy as np

from src.germination.structures import Protrusion


def ridge_response(maps, scales, shaved_mask=None, *, pale=False):
    """Resposta direcional da Hessiana, ponderada pela coerência transversal."""
    luminance = maps.lightness - maps.darkness
    chroma_boost = maps.chroma * 1.55 + (maps.greenness * 0.8 if getattr(maps, "greenness", None) is not None else 0)
    dark_chr = np.where(
        (maps.darkness >= 11.0) & (maps.chroma >= 3.5),
        np.minimum(maps.darkness, 35.0) * 0.42 + maps.chroma * 0.85,
        0.0,
    ).astype(np.float32)
    best = np.zeros_like(luminance)
    # Nos núcleos claros, o reforço de croma e sombras também realça a trama.
    channels = ((luminance, 1.), (maps.chroma, 4.)) if pale else (
        (luminance, 0.8), (chroma_boost, 4.2), (dark_chr, 4.6))
    for channel, min_val in channels:
        for sigma in scales:
            smooth = cv2.GaussianBlur(channel, (0, 0), sigma)
            gain = sigma ** 2 / 4
            xx = cv2.Sobel(smooth, -1, 2, 0, scale=gain)
            yy = cv2.Sobel(smooth, -1, 0, 2, scale=gain)
            xy = cv2.Sobel(smooth, -1, 1, 1, scale=gain)
            delta = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
            normal = (xx + yy - delta) * 0.5
            tangent = (xx + yy + delta) * 0.5
            response = np.maximum(-normal - np.abs(tangent), 0)
            response[channel < min_val] = 0
            best = np.maximum(best, response)
    if shaved_mask is not None and shaved_mask.any():
        best = np.maximum(best, np.where(shaved_mask > 0, 5.0, 0.0).astype(np.float32))
    return best


def thin(mask):
    """Afinamento de Zhang–Suen em duas subiterações até estabilizar."""
    padded = np.pad(mask.astype(np.uint8), 1)
    core = padded[1:-1, 1:-1]
    ring = (padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:],
            padded[2:, 2:], padded[2:, 1:-1], padded[2:, :-2],
            padded[1:-1, :-2], padded[:-2, :-2])
    n, _, e, _, s, _, w, _ = ring
    while True:
        changed = False
        for phase in (0, 1):
            count = sum(ring)
            entries = sum(((a == 0) & (b != 0)).astype(np.uint8)
                          for a, b in zip(ring, ring[1:] + ring[:1]))
            breaks = ((n*e*s + e*s*w) if phase == 0 else (n*e*w + n*s*w)) == 0
            remove = (core > 0) & (count >= 2) & (count <= 6) & (entries == 1) & breaks
            if remove.any():
                core[remove] = 0
                changed = True
        if not changed:
            return core.astype(bool)


def longest_path(mask, distance):
    """Maior caminho mínimo sobre o esqueleto a partir do contato proximal."""
    skeleton = thin(mask)
    if not skeleton.any():
        return 0., np.zeros_like(mask), 0.
    proximal = distance[skeleton].min()
    starts = np.argwhere(skeleton & (distance <= proximal + 0.5))
    costs = {tuple(p): 0. for p in starts}
    previous = {}
    queue = [(0., y, x) for y, x in sorted(costs)]
    height, width = mask.shape
    while queue:
        cost, y, x = heappop(queue)
        if cost != costs[y, x]:
            continue
        for dy, dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            point = (y + dy, x + dx)
            if not (0 <= point[0] < height and 0 <= point[1] < width and skeleton[point]):
                continue
            new = cost + hypot(dx, dy)
            if new < costs.get(point, float('inf')):
                costs[point] = new
                previous[point] = (y, x)
                heappush(queue, (new, *point))
    end = max(costs, key=costs.get)
    tip = end
    path = np.zeros_like(mask, dtype=np.uint8)
    length = costs[end]
    while True:
        path[end] = 1
        if end not in previous:
            chord = hypot(tip[0] - end[0], tip[1] - end[1])
            return length, path, length / chord if chord else 0.
        end = previous[end]


def ellipse_error(core):
    contours, _ = cv2.findContours(core.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return 0.
    fitted = np.zeros_like(core, dtype=np.uint8)
    cv2.ellipse(fitted, cv2.fitEllipse(contour), 1, -1)
    return np.count_nonzero(core & (fitted == 0)) / np.count_nonzero(core)


def attached_regions(weak, allowed, distance, pale):
    masks = [weak]
    if pale:
        # Conserva o traçado original e permite uma falha curta de contraste.
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, disk)
        masks.append(allowed & (closed != 0))
    for mask in masks:
        _, labels = cv2.connectedComponents(mask.astype(np.uint8))
        for idx in np.unique(labels[(distance <= (3.5 if pale else 2.2)) & mask]):
            yield labels == idx


def trace_radicles(labels, seeds, response, valid, cfg, *, pale_labels=(), pale_response=None):
    owner = np.zeros_like(labels)
    candidates = np.zeros_like(labels, dtype=np.uint8)
    traces = {}
    details = {}
    conflicts = set()
    disputed = np.zeros_like(valid, dtype=bool)
    for seed in seeds:
        radius = int(np.ceil(cfg.root_radius_ratio * seed.length_px))
        x, y, w, h = seed.bbox
        crop = np.s_[max(0,y-radius):y+h+radius, max(0,x-radius):x+w+radius]
        local = labels[crop]
        core = local == seed.label
        distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        guard = max(1., cfg.root_guard_ratio * seed.length_px)
        allowed = valid[crop] & (distance <= radius) & (local == 0)
        score = pale_response[crop] if seed.label in pale_labels else response[crop]
        scale_factor = min(1.0, max(0.70, seed.length_px / 20.0))
        weak_t = cfg.root_weak * scale_factor
        strong_t = cfg.root_strong * scale_factor
        weak = allowed & (score >= weak_t)
        candidates[crop][weak] = 255
        best = Protrusion(0., 0, False)
        best_mask = np.zeros_like(core)
        best_length = 0.
        best_tortuosity = 0.
        shared = False
        contact = 3.5 if seed.label in pale_labels else 2.2
        for region in attached_regions(weak, allowed, distance, seed.label in pale_labels):
            if not np.any(region & (distance <= guard + 3.5) & (score >= strong_t)):
                continue
            outside = region & (distance > guard)
            pieces, parts = cv2.connectedComponents(outside.astype(np.uint8))
            for i in range(1, pieces):
                part = parts == i
                if distance[part].min() > guard + contact:
                    continue
                length, path, tortuosity = longest_path(part, distance)
                extent = float(distance[part].max())
                area = int(part.sum())
                if length < 2 or extent <= guard + 1:
                    continue
                if area / length > max(3.5, cfg.root_width_ratio * seed.width_px):
                    continue
                if extent < 4.5 and length > 1.8 * extent:
                    continue
                # Reconstruir apenas o ramo principal e sua largura local.
                half_width = max(1, min(4, round(area / length / 2)))
                disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*half_width+1,)*2)
                support = part & (cv2.dilate(path, disk) > 0)
                if length > best_length:
                    best_length, best_mask = length, support
                    best_tortuosity = tortuosity
                    best = Protrusion(float(distance[support].max()), int(support.sum()), False)
                    shared = bool(np.any((local > 0) & ~core & (cv2.dilate(region.astype(np.uint8), np.ones((3,3), np.uint8)) > 0)))
        best.shared = shared
        overlap = best_mask & (owner[crop] != 0)
        if overlap.any():
            conflicts.update(np.unique(owner[crop][overlap]))
            conflicts.add(seed.label)
            disputed[crop] |= overlap
        owner[crop][best_mask] = seed.label
        traces[seed.label] = best
        details[seed.label] = dict(trace_channel="pale" if seed.label in pale_labels else "multichannel",
                                   geodesic_px=round(best_length, 2),
                                   tortuosity=round(best_tortuosity, 2),
                                   mean_width_px=round(best.area / best_length, 2) if best_length else 0.,
                                   ridge_mean=round(float(score[best_mask].mean()), 2) if best.area else 0.,
                                   ellipse_excess=round(float(ellipse_error(core)), 3),
                                   broad_component=False)
    for label in conflicts:
        traces[label].shared = True
    owner[disputed] = 0
    return traces, owner, candidates, details
