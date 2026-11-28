"""Região de interesse (papel germitest) e objetos estranhos sobre o papel."""

from typing import Tuple

import cv2
import numpy as np

from src.germination.color import DifferenceMaps


def _disk(radius: int) -> np.ndarray:
    d = 2 * max(1, int(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Preenche buracos internos de uma máscara binária (0/255)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def detect_paper_roi(
    bgr: np.ndarray,
    max_saturation: int = 45,
    min_value: int = 110,
    close_px: int = 25,
    margin_px: int = 12,
    maps: DifferenceMaps = None,
) -> np.ndarray:
    """Detecta o papel como o maior componente claro e pouco saturado.

    Passos: limiar em HSV (S baixo, V alto, mais extensão suave para papel
    úmido sombreado sem absorver réguas impressas) -> maior componente conexo ->
    fechamento (une regiões separadas por dobras/manchas) -> preenchimento de
    buracos (sementes e plântulas, que são saturadas/escuras, ficam dentro da
    ROI) -> erosão da margem (bordas do papel geram sombras).

    Retorna máscara 0/255. Se nenhum papel for encontrado, retorna máscara vazia.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v_ch = hsv[..., 2]
    bright_paper = (hsv[..., 1] <= max_saturation) & (v_ch >= min_value)
    local_grad = cv2.morphologyEx(v_ch, cv2.MORPH_GRADIENT, _disk(3))
    shadow_ok = (hsv[..., 1] <= min(38, max_saturation)) & (v_ch >= 75) & (local_grad <= 26)
    if maps is not None:
        shadow_ok &= maps.darkness < 14.0
    cand = (bright_paper | shadow_ok).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _disk(2))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n <= 1:
        return np.zeros(cand.shape, np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    paper = (labels == largest).astype(np.uint8) * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, _disk(close_px))
    paper = fill_holes(paper)
    if margin_px > 0:
        paper = cv2.erode(paper, _disk(margin_px))
    return paper


def detect_exclusions(
    maps: DifferenceMaps,
    roi: np.ndarray,
    seed_dark_threshold: float,
    max_seed_area: int,
    bright_lightness: float,
    bright_min_area: int,
    dilate_px: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Marca objetos que não podem ser sementes nem estruturas.

    * objetos escuros com área > ``max_seed_area`` (régua, adesivo, dedo);
    * objetos muito mais claros que o papel e grandes (cartão/etiqueta).

    Retorna (máscara de exclusão dilatada, máscara de objetos grandes escuros).
    """
    dark = ((maps.darkness > seed_dark_threshold) & (roi > 0)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    big_dark = np.zeros_like(dark)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > max_seed_area:
            big_dark[labels == i] = 255

    bright = ((maps.lightness > bright_lightness) & (roi > 0)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, _disk(3))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    big_bright = np.zeros_like(bright)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= bright_min_area:
            big_bright[labels == i] = 255
    big_bright = fill_holes(big_bright)  # marcas impressas no cartão

    exclusion = cv2.bitwise_or(big_dark, big_bright)
    if dilate_px > 0 and exclusion.any():
        exclusion = cv2.dilate(exclusion, _disk(dilate_px))
    return exclusion, big_dark
