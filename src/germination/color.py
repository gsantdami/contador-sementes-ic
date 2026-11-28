"""Mede a diferença de cor e luminosidade entre cada ponto e o papel ao redor."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DifferenceMaps:
    darkness: np.ndarray
    lightness: np.ndarray
    chroma: np.ndarray
    background_l: np.ndarray
    greenness: np.ndarray = None
    yellowness: np.ndarray = None


def _odd(k: int) -> int:
    k = max(3, int(k))
    return k if k % 2 == 1 else k + 1


def _median_float(channel: np.ndarray, k: int, offset: float, scale: float) -> np.ndarray:
    """Calcula a mediana local de um canal com valores decimais."""
    u = np.clip((channel + offset) * scale, 0, 255).astype(np.uint8)
    return cv2.medianBlur(u, k).astype(np.float32) / scale - offset


def compute_difference_maps(
    bgr: np.ndarray, background_kernel: int = 61, chroma_sigma: float = 1.0
) -> DifferenceMaps:
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    k = _odd(background_kernel)
    bg_l = _median_float(lab[..., 0], k, 0.0, 2.55)
    bg_a = _median_float(lab[..., 1], k, 32.0, 4.0)
    bg_b = _median_float(lab[..., 2], k, 32.0, 4.0)
    d_l = bg_l - lab[..., 0]
    darkness = np.clip(d_l, 0, None)
    lightness = np.clip(-d_l, 0, None)
    da = lab[..., 1] - bg_a
    db = lab[..., 2] - bg_b
    chroma = np.sqrt(da ** 2 + db ** 2)
    greenness = np.clip(-da, 0, None)
    yellowness = np.clip(db, 0, None)
    if chroma_sigma > 0:
        chroma = cv2.GaussianBlur(chroma, (0, 0), chroma_sigma)
        greenness = cv2.GaussianBlur(greenness, (0, 0), chroma_sigma)
        yellowness = cv2.GaussianBlur(yellowness, (0, 0), chroma_sigma)
    return DifferenceMaps(
        darkness=darkness,
        lightness=lightness,
        chroma=chroma,
        background_l=bg_l,
        greenness=greenness,
        yellowness=yellowness,
    )
