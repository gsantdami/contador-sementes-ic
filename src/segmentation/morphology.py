"""Module responsible for morphological operations on binary masks.

Applies mathematical morphology (Opening, Closing, Fill Holes) to remove
isolated noise pixels and close gaps inside seed bodies without
distorting seed boundaries.
"""

from typing import Optional
import cv2
import numpy as np


def get_structuring_element(
    shape: str = "ellipse",
    ksize: int = 3,
) -> np.ndarray:
    """Creates a morphological structuring element.

    Args:
        shape: Kernel geometry ('ellipse', 'rect', 'cross').
        ksize: Size of the structuring element (width and height).

    Returns:
        np.ndarray: Structuring element kernel.
    """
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
    """Applies morphological opening (Erosion followed by Dilation).

    Removes small isolated noise specks (such as paper dust or fiber particles)
    smaller than the kernel size while preserving the general shape of seeds.

    Args:
        mask: Binary mask (0 or 255).
        ksize: Kernel window size (default: 3).
        shape: Kernel shape ('ellipse', 'rect', 'cross').
        iterations: Number of times opening is applied.

    Returns:
        np.ndarray: Cleaned binary mask.
    """
    kernel = get_structuring_element(shape, ksize)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_closing(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Applies morphological closing (Dilation followed by Erosion).

    Bridges small internal holes, cracks, or specular reflections inside
    seeds without expanding their external dimensions significantly.

    Args:
        mask: Binary mask (0 or 255).
        ksize: Kernel window size (default: 3).
        shape: Kernel shape ('ellipse', 'rect', 'cross').
        iterations: Number of times closing is applied.

    Returns:
        np.ndarray: Closed binary mask.
    """
    kernel = get_structuring_element(shape, ksize)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fills internal holes within connected foreground regions.

    Uses external contours and fills their interiors, ensuring that specular
    reflections or internal gaps are closed without leaking if image boundaries
    contain foreground/dark pixels.

    Args:
        mask: Binary mask (0 or 255).

    Returns:
        np.ndarray: Mask with completely filled internal regions.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def clear_border_artifacts(
    mask: np.ndarray,
    margin: int = 1,
) -> np.ndarray:
    """Removes foreground connected components touching image boundaries.

    In the project context, seeds rest entirely inside the sheet of paper.
    Dark regions touching the image perimeter (table surface outside paper,
    photographic vignetting, or boundary shadows) are non-seed artifacts.

    Args:
        mask: Binary mask (0 or 255).
        margin: Thickness in pixels from boundary to consider touching.

    Returns:
        np.ndarray: Mask with border-touching components removed.
    """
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
    """Applies the recommended sequential morphological cleaning pipeline.

    Order:
        1. Clear Border Artifacts (optional, removes table/shadow margins).
        2. Morphological Opening (removes small background specks).
        3. Morphological Closing (joins disjoint internal boundaries).
        4. Fill Holes (ensures solid internal representation).

    Args:
        mask: Raw binary mask from segmentation.
        open_ksize: Kernel size for opening.
        close_ksize: Kernel size for closing.
        shape: Kernel shape ('ellipse', 'rect', 'cross').
        iterations: Number of iterations.
        fill_internal_holes: Whether to fill internal cavities.
        clear_borders: Whether to remove components touching image boundaries.

    Returns:
        tuple[np.ndarray, dict]: (cleaned_mask, intermediate_masks)
    """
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
