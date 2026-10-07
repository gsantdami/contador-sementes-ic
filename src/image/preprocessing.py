"""Module responsible for image preprocessing operations.

Prepares raw images for the segmentation stage through explainable
classical operations such as grayscale conversion, noise reduction,
and optional illumination normalization.
"""

from typing import Optional
import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converts a BGR color image to single-channel 8-bit grayscale.

    Args:
        image: Color image in BGR format (HxWxC, uint8) or already grayscale.

    Returns:
        np.ndarray: Grayscale image (HxW, uint8).
    """
    if len(image.shape) == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def reduce_noise(
    gray: np.ndarray,
    method: str = "gaussian",
    ksize: int = 5,
    sigma: float = 0.0,
) -> np.ndarray:
    """Reduces high-frequency noise while preserving object boundaries.

    Args:
        gray: Grayscale input image (HxW, uint8).
        method: Noise reduction algorithm ('gaussian', 'median', 'bilateral', or 'none').
        ksize: Kernel window size. Must be an odd positive integer (e.g. 3, 5, 7).
        sigma: Standard deviation for Gaussian kernel. If 0, computed from ksize.

    Returns:
        np.ndarray: Smoothed grayscale image.

    Raises:
        ValueError: If unsupported method or invalid kernel size is given.
    """
    if method == "none":
        return gray.copy()

    if ksize % 2 == 0 or ksize < 1:
        raise ValueError(f"Kernel size must be a positive odd integer, got: {ksize}")

    method_lower = method.lower()
    if method_lower == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), sigmaX=sigma)
    elif method_lower == "median":
        return cv2.medianBlur(gray, ksize)
    elif method_lower == "bilateral":
        # Bilateral filter preserves sharp edges between dark seeds and bright paper
        d = ksize
        sigma_color = 75.0
        sigma_space = 75.0
        return cv2.bilateralFilter(gray, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    else:
        raise ValueError(
            f"Unsupported noise reduction method '{method}'. "
            "Choose from 'gaussian', 'median', 'bilateral', or 'none'."
        )


def normalize_illumination(
    gray: np.ndarray,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalizes illumination variations across the photograph.

    Args:
        gray: Grayscale input image (HxW, uint8).
        method: Technique to use ('clahe', 'tophat', 'none').
        clip_limit: Threshold for contrast limiting in CLAHE.
        tile_grid_size: Grid size for local histogram equalization in CLAHE.

    Returns:
        np.ndarray: Illumination-adjusted grayscale image.
    """
    if method == "none":
        return gray.copy()

    method_lower = method.lower()
    if method_lower == "clahe":
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray)
    elif method_lower == "tophat":
        # Black top-hat extracts dark objects on bright background
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        # Invert blackhat back to seed-dark representation
        return 255 - blackhat
    else:
        raise ValueError(f"Unsupported normalization method '{method}'.")


def preprocess_image(
    image: np.ndarray,
    apply_blur: bool = True,
    blur_method: str = "gaussian",
    blur_ksize: int = 5,
    blur_sigma: float = 0.0,
    normalize_light: bool = False,
    norm_method: str = "clahe",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Complete preprocessing sequence for seed counting.

    Pipeline:
        BGR Image -> Grayscale -> (Optional Normalization) -> (Optional Smoothing)

    Args:
        image: Original input BGR image (HxWxC).
        apply_blur: Whether to apply smoothing before segmentation.
        blur_method: Filtering method ('gaussian', 'median', 'bilateral').
        blur_ksize: Size of smoothing kernel.
        blur_sigma: Gaussian sigma parameter.
        normalize_light: Whether to normalize illumination.
        norm_method: Normalization method ('clahe' or 'tophat').

    Returns:
        tuple[np.ndarray, dict]: (final_preprocessed_gray, dict_of_intermediate_images)
    """
    intermediates: dict[str, np.ndarray] = {"original": image.copy()}

    # 1. Grayscale conversion
    gray = to_grayscale(image)
    intermediates["grayscale"] = gray.copy()

    # 2. Illumination normalization (optional)
    if normalize_light:
        gray = normalize_illumination(gray, method=norm_method)
        intermediates["normalized"] = gray.copy()

    # 3. Noise reduction
    if apply_blur:
        gray = reduce_noise(gray, method=blur_method, ksize=blur_ksize, sigma=blur_sigma)
        intermediates["blurred"] = gray.copy()

    return gray, intermediates
