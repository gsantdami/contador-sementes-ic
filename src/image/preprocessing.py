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


def resize_image(
    image: np.ndarray,
    max_dimension: Optional[int] = None,
) -> tuple[np.ndarray, float]:
    """Resizes an image maintaining its aspect ratio if its largest dimension exceeds max_dimension.

    Args:
        image: Input image array (HxW or HxWxC).
        max_dimension: Maximum allowed size for width or height (e.g. 1200). If None, returns original.

    Returns:
        tuple[np.ndarray, float]: (resized_image, scale_factor)
    """
    if max_dimension is None:
        return image.copy(), 1.0

    h, w = image.shape[:2]
    max_dim = max(h, w)
    if max_dim <= max_dimension:
        return image.copy(), 1.0

    scale = max_dimension / float(max_dim)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    return resized, scale


def estimate_background_surface(
    gray: np.ndarray,
    base_dim: int = 400,
    blur_ksize: int = 11,
) -> np.ndarray:
    """Estimates the smooth background illumination surface of the paper sheet.

    Uses downscaled morphological dilation and median filtering to compute the
    background envelope efficiently without being sensitive to local dark seeds.

    Args:
        gray: Grayscale input image (HxW, uint8).
        base_dim: Resolution dimension for downsampled surface modeling (default: 400).
        blur_ksize: Median filter kernel size for smoothing the background map.

    Returns:
        np.ndarray: Background intensity map at original resolution (HxW, uint8).
    """
    h, w = gray.shape
    max_d = max(h, w)
    scale = min(1.0, float(base_dim) / float(max_d))
    small_w, small_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Kernel sized to span across typical seed bodies
    k_size = max(25, int(round(max(small_w, small_h) * 0.08)) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_DILATE, k)
    if blur_ksize > 1:
        eff_ksize = min(blur_ksize, min(small_w, small_h)) | 1
        if eff_ksize >= 3:
            bg_small = cv2.medianBlur(bg_small, eff_ksize)

    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    return bg


def normalize_illumination(
    gray: np.ndarray,
    method: str = "background",
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalizes illumination variations across the photograph.

    Args:
        gray: Grayscale input image (HxW, uint8).
        method: Technique to use ('background', 'clahe', 'tophat', 'none').
        clip_limit: Threshold for contrast limiting in CLAHE.
        tile_grid_size: Grid size for local histogram equalization in CLAHE.

    Returns:
        np.ndarray: Illumination-adjusted grayscale image.
    """
    if method == "none":
        return gray.copy()

    method_lower = method.lower()
    if method_lower in ("background", "shading"):
        bg = estimate_background_surface(gray)
        norm = np.clip(
            (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0,
            0,
            255,
        ).astype(np.uint8)
        return norm
    elif method_lower == "clahe":
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray)
    elif method_lower == "tophat":
        # Black top-hat extracts dark objects on bright background
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        return 255 - blackhat
    else:
        raise ValueError(
            f"Unsupported normalization method '{method}'. "
            "Supported: 'background', 'clahe', 'tophat', 'none'."
        )


def preprocess_image(
    image: np.ndarray,
    apply_blur: bool = True,
    blur_method: str = "gaussian",
    blur_ksize: int = 5,
    blur_sigma: float = 0.0,
    normalize_light: bool = False,
    norm_method: str = "background",
    max_dimension: Optional[int] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Complete preprocessing sequence for seed counting.

    Pipeline:
        BGR Image -> (Optional Resize) -> Grayscale -> (Optional Normalization) -> (Optional Smoothing)

    Args:
        image: Original input BGR image (HxWxC).
        apply_blur: Whether to apply smoothing before segmentation.
        blur_method: Filtering method ('gaussian', 'median', 'bilateral').
        blur_ksize: Size of smoothing kernel.
        blur_sigma: Gaussian sigma parameter.
        normalize_light: Whether to normalize illumination.
        norm_method: Normalization method ('background', 'clahe', 'tophat').
        max_dimension: Optional maximum width/height dimension to resize high-res images.

    Returns:
        tuple[np.ndarray, dict]: (final_preprocessed_gray, dict_of_intermediate_images)
    """
    intermediates: dict[str, np.ndarray] = {"original": image.copy()}

    # 0. Optional downsampling/resizing for high-resolution images
    if max_dimension is not None:
        image, scale_factor = resize_image(image, max_dimension=max_dimension)
        if scale_factor < 1.0:
            intermediates["resized"] = image.copy()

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
