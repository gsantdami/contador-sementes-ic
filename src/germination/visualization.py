"""Gera imagens para conferir a análise de germinação."""

from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.germination.result import SeedState, SeedStatus

STATUS_COLORS = {
    SeedStatus.GERMINATED: (0, 200, 0),
    SeedStatus.NOT_GERMINATED: (0, 0, 230),
    SeedStatus.INCONCLUSIVE: (0, 200, 255),
}
STATUS_TAGS = {SeedStatus.GERMINATED: "G", SeedStatus.NOT_GERMINATED: "N", SeedStatus.INCONCLUSIVE: "?"}


def draw_germination_overlay(
    bgr: np.ndarray,
    seeds: List[SeedState],
    seed_labels: np.ndarray,
    protrusion_owner: np.ndarray,
    roi: np.ndarray,
    exclusion: np.ndarray,
) -> np.ndarray:
    out = bgr.copy()
    if exclusion.any():
        gray = out.copy()
        gray[exclusion > 0] = (128, 128, 128)
        out = cv2.addWeighted(gray, 0.45, out, 0.55, 0)
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 120, 0), 2)
    prot_mask = ((protrusion_owner > 0) & (seed_labels == 0)).astype(np.uint8) * 255
    if prot_mask.any():
        out[prot_mask > 0] = (255, 255, 0)
        p_cnts, _ = cv2.findContours(prot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, p_cnts, -1, (255, 220, 0), 1)
    for s in seeds:
        color = STATUS_COLORS[s.status]
        x, y, w, h = s.bbox
        comp = (seed_labels[y:y + h, x:x + w] == s.id).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
        cv2.drawContours(out, cnts, -1, color, 2)
        cv2.rectangle(out, (x - 4, y - 4), (x + w + 4, y + h + 4), color, 1)
        label = f"{s.id}{STATUS_TAGS[s.status]}"
        org = (x + w + 5, max(12, y))
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def add_count_header(image: np.ndarray, germinated: int, not_germinated: int,
                     inconclusive: int) -> np.ndarray:
    """Acrescenta as contagens acima da foto e mantém as marcações visíveis."""
    width = image.shape[1]
    size = max(16, min(64, width // 48))
    font = ImageFont.load_default(size=size)
    labels = [
        (f"Germinadas: {germinated}", "#91e49e"),
        (f"Não germinadas: {not_germinated}", "#ffa49e"),
        (f"Inconclusivas: {inconclusive}", "#ffe48a"),
        (f"Total: {germinated + not_germinated + inconclusive}", "white"),
    ]
    pad = size // 2
    width = max(width, 2 * pad + max(int(np.ceil(font.getlength(s))) for s, _ in labels))
    x = y = pad
    line_height = size + pad
    positions = []
    for label, color in labels:
        length = int(np.ceil(font.getlength(label)))
        if x > pad and x + length + pad > width:
            x = pad
            y += line_height
        positions.append(((x, y), label, color))
        x += length + size
    height = y + line_height
    panel = Image.new("RGB", (width, height), "#191919")
    draw = ImageDraw.Draw(panel)
    for position, label, color in positions:
        draw.text(position, label, font=font, fill=color, anchor="lt")
    out = cv2.copyMakeBorder(image, height, 0, 0, width - image.shape[1], cv2.BORDER_CONSTANT)
    out[:height] = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
    return out


def make_focus_grid(
    original: np.ndarray, overlay: np.ndarray, seeds: List[SeedState],
    radius: int = 70, tile: int = 220,
) -> np.ndarray:
    """Mostra cada semente ampliada ao lado da sua marcação."""
    if not seeds:
        blank = np.full((tile, tile * 2, 3), 40, np.uint8)
        cv2.putText(blank, "Nenhuma semente detectada", (12, tile // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return blank

    rows = []
    h, w = original.shape[:2]
    for seed in seeds:
        cx, cy = (int(round(v)) for v in seed.centroid)
        x0, x1 = max(0, cx - radius), min(w, cx + radius)
        y0, y1 = max(0, cy - radius), min(h, cy + radius)
        before = cv2.resize(original[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_LINEAR)
        after = cv2.resize(overlay[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_LINEAR)
        row = np.hstack((before, after))
        color = STATUS_COLORS[seed.status]
        cv2.rectangle(row, (0, 0), (tile * 2, 28), (25, 25, 25), cv2.FILLED)
        length = seed.root_evidence.get("geodesic_px")
        label = f"{seed.id}{STATUS_TAGS[seed.status]}  alcance={seed.protrusion_extent_px:.1f}px"
        if length is not None:
            label += f"  trajeto={length:.1f}px"
        cv2.putText(row, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.line(row, (tile, 0), (tile, tile), (255, 255, 255), 2)
        rows.append(row)
    return np.vstack(rows)


def make_steps_grid(intermediates: Dict[str, np.ndarray], tile_width: int = 480, cols: int = 3) -> np.ndarray:
    tiles = []
    for name, img in intermediates.items():
        if img.ndim == 2:
            if img.dtype != np.uint8:
                img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        t = cv2.resize(img, (tile_width, int(h * tile_width / w)), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (tile_width, 24), (0, 0, 0), cv2.FILLED)
        cv2.putText(t, name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
