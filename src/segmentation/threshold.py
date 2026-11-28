"""Separa as sementes do fundo pela intensidade dos pixels."""

from typing import Tuple
import cv2
import numpy as np


def apply_otsu_threshold(
    gray: np.ndarray,
    inverse: bool = True,
) -> Tuple[np.ndarray, float]:
    """Calcula o limiar pelo método de Otsu e gera a máscara."""
    flag = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    thresh_val, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    return mask, float(thresh_val)


def apply_adaptive_threshold(
    gray: np.ndarray,
    block_size: int = 51,
    c: float = 10.0,
    inverse: bool = True,
    method: str = "gaussian",
) -> np.ndarray:
    """Calcula um limiar por região para compensar diferenças de iluminação."""
    if block_size % 2 == 0 or block_size <= 1:
        raise ValueError(f"block_size must be an odd integer > 1, got {block_size}")

    flag = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    adapt_type = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method.lower() == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )

    mask = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=adapt_type,
        thresholdType=flag,
        blockSize=block_size,
        C=c,
    )
    return mask


def apply_fixed_threshold(
    gray: np.ndarray,
    thresh_value: int = 127,
    inverse: bool = True,
) -> np.ndarray:
    """Gera a máscara usando um limiar fixo."""
    flag = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, thresh_value, 255, flag)
    return mask


def segment_seeds(
    gray: np.ndarray,
    method: str = "otsu",
    fixed_thresh: int = 127,
    adaptive_block_size: int = 51,
    adaptive_c: float = 10.0,
    inverse: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Separa as sementes do fundo usando o método escolhido."""
    method_lower = method.lower()
    info = {"method": method_lower, "inverse": inverse}

    if method_lower == "otsu":
        mask, t_val = apply_otsu_threshold(gray, inverse=inverse)
        info["threshold_value"] = t_val
    elif method_lower == "adaptive":
        mask = apply_adaptive_threshold(
            gray,
            block_size=adaptive_block_size,
            c=adaptive_c,
            inverse=inverse,
        )
        info["block_size"] = adaptive_block_size
        info["c"] = adaptive_c
    elif method_lower == "fixed":
        mask = apply_fixed_threshold(gray, thresh_value=fixed_thresh, inverse=inverse)
        info["threshold_value"] = fixed_thresh
    else:
        raise ValueError(
            f"Unsupported segmentation method '{method}'. "
            "Supported methods are 'otsu', 'adaptive', 'fixed'."
        )

    return mask, info
