"""Limpa as regiões da máscara com operações morfológicas."""

from typing import Optional
import cv2
import numpy as np


def get_structuring_element(
    shape: str = "ellipse",
    ksize: int = 3,
) -> np.ndarray:
    """Cria o elemento usado nas operações morfológicas."""
    shapes_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    cv_shape = shapes_map.get(shape.lower(), cv2.MORPH_ELLIPSE)
    return cv2.getStructuringElement(cv_shape, (ksize, ksize))


def apply_opening(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Aplica uma erosão seguida de dilatação."""
    kernel = get_structuring_element(shape, ksize)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_closing(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Aplica uma dilatação seguida de erosão."""
    kernel = get_structuring_element(shape, ksize)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Preenche os espaços vazios dentro das regiões da máscara."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def clear_border_artifacts(
    mask: np.ndarray,
    margin: int = 1,
) -> np.ndarray:
    """Remove as regiões que tocam a borda da imagem."""
    h, w = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    cleaned = np.zeros_like(mask)

    for i in range(1, num_labels):
        x, y, bw, bh, _ = stats[i]
        touches = (x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin)
        if not touches:
            cleaned[labels == i] = 255

    return cleaned


def clean_mask(
    mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 3,
    shape: str = "ellipse",
    iterations: int = 1,
    fill_internal_holes: bool = True,
    clear_borders: bool = False,
) -> tuple[np.ndarray, dict]:
    """Aplica as etapas de limpeza da máscara."""
    history: dict[str, np.ndarray] = {"raw_mask": mask.copy()}

    result = mask
    if clear_borders:
        result = clear_border_artifacts(result)
        history["after_clear_borders"] = result.copy()

    if open_ksize > 0:
        result = apply_opening(result, ksize=open_ksize, shape=shape, iterations=iterations)
        history["after_opening"] = result.copy()

    if close_ksize > 0:
        result = apply_closing(result, ksize=close_ksize, shape=shape, iterations=iterations)
        history["after_closing"] = result.copy()

    if fill_internal_holes:
        result = fill_holes(result)
        history["after_fill_holes"] = result.copy()

    return result, history
