"""Prepara as imagens para separar as sementes do fundo."""

from typing import Optional
import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converte uma imagem BGR para tons de cinza de 8 bits."""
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
    """Reduz o ruído na imagem em tons de cinza."""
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
    """Reduz imagens acima do tamanho máximo e mantém suas proporções."""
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
    """Estima a iluminação do papel em cada região da imagem."""
    h, w = gray.shape
    max_d = max(h, w)
    scale = min(1.0, float(base_dim) / float(max_d))
    small_w, small_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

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
    """Corrige as diferenças de iluminação na foto."""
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
    """Prepara uma imagem para a contagem de sementes."""
    intermediates: dict[str, np.ndarray] = {"original": image.copy()}

    if max_dimension is not None:
        image, scale_factor = resize_image(image, max_dimension=max_dimension)
        if scale_factor < 1.0:
            intermediates["resized"] = image.copy()

    gray = to_grayscale(image)
    intermediates["grayscale"] = gray.copy()

    if normalize_light:
        gray = normalize_illumination(gray, method=norm_method)
        intermediates["normalized"] = gray.copy()

    if apply_blur:
        gray = reduce_noise(gray, method=blur_method, ksize=blur_ksize, sigma=blur_sigma)
        intermediates["blurred"] = gray.copy()

    return gray, intermediates
