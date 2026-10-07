"""Module responsible for intensity-based segmentation of seeds.

Under the project premise, dark seeds rest on bright white paper.
Therefore, binary masks produce:
    Foreground (Seeds) -> 255
    Background (Paper) -> 0
"""

from typing import Tuple
import cv2
import numpy as np


def apply_otsu_threshold(
    gray: np.ndarray,
    inverse: bool = True,
) -> Tuple[np.ndarray, float]:
    """Applies Otsu's bimodal automatic thresholding.

    Otsu automatically calculates the optimal intensity threshold
    minimizing intra-class variance between the two dominant modes
    (bright paper and dark seeds).

    Args:
        gray: Grayscale input image (HxW, uint8).
        inverse: If True, dark objects become 255 and bright background becomes 0.

    Returns:
        tuple[np.ndarray, float]: Binary mask (0 or 255) and calculated threshold value.
    """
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
    """Applies adaptive thresholding for scenes with non-uniform lighting or shadows.

    Calculates thresholds locally across neighborhood windows.

    Args:
        gray: Grayscale input image (HxW, uint8).
        block_size: Size of pixel neighborhood (odd integer > 1).
        c: Constant subtracted from the mean or weighted mean.
        inverse: If True, dark objects become 255.
        method: Neighborhood calculation method ('gaussian' or 'mean').

    Returns:
        np.ndarray: Binary mask (0 or 255).
    """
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
    """Applies global fixed thresholding.

    Used primarily as a baseline comparison against automatic methods.

    Args:
        gray: Grayscale input image (HxW, uint8).
        thresh_value: Cut-off threshold value (0-255).
        inverse: If True, values below threshold become 255.

    Returns:
        np.ndarray: Binary mask (0 or 255).
    """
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
    """Performs segmentation using the selected strategy.

    Args:
        gray: Grayscale input image (HxW, uint8).
        method: Strategy name ('otsu', 'adaptive', 'fixed').
        fixed_thresh: Threshold value for fixed method.
        adaptive_block_size: Neighborhood size for adaptive method.
        adaptive_c: Constant for adaptive method.
        inverse: Whether to invert (dark objects -> 255).

    Returns:
        tuple[np.ndarray, dict]: (binary_mask, info_dictionary)
    """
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
