"""Module responsible for separating touching/grouped seeds using Watershed.

Implements the classical mathematical morphology pipeline:
    Binary Mask
        ↓
    Distance Transform (Euclidean distance to closest boundary)
        ↓
    Sure Foreground Detection (Local peaks / threshold ratio)
        ↓
    Sure Background Identification (Dilation)
        ↓
    Unknown Boundary Zone
        ↓
    Marker Labeling
        ↓
    Watershed Segmentation
        ↓
    Individual Separated Seeds
"""

from typing import Optional, List, Dict, Any, Tuple
import cv2
import numpy as np
from .components import compute_contour_properties


def apply_distance_transform(mask: np.ndarray) -> np.ndarray:
    """Calculates the Euclidean Distance Transform of the binary mask.

    For each foreground pixel, computes the Euclidean distance to the
    nearest background pixel. Center points of seeds form local maxima.

    Args:
        mask: Binary mask (0 background, 255 foreground).

    Returns:
        np.ndarray: Distance map (float32).
    """
    return cv2.distanceTransform(mask, distanceType=cv2.DIST_L2, maskSize=5)


def find_watershed_markers(
    dist_transform: np.ndarray,
    mask: np.ndarray,
    threshold_ratio: float = 0.4,
    bg_dilate_ksize: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derives watershed markers and region zones from the distance transform.

    Args:
        dist_transform: Distance transform matrix (float32).
        mask: Cleaned binary mask (uint8, 0 or 255).
        threshold_ratio: Fraction of max distance required to count as sure seed center.
                         Lower values split more; higher values merge.
        bg_dilate_ksize: Kernel size for sure background dilation.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            (markers, sure_fg, sure_bg, unknown_zone)
    """
    max_val = float(dist_transform.max())
    if max_val == 0:
        # Empty mask
        markers = np.zeros(mask.shape, dtype=np.int32)
        empty_u8 = np.zeros(mask.shape, dtype=np.uint8)
        return markers, empty_u8, empty_u8, empty_u8

    # 1. Sure foreground: peaks of the distance transform
    thresh_val = threshold_ratio * max_val
    _, sure_fg = cv2.threshold(dist_transform, thresh_val, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)

    # 2. Sure background: dilate mask so background definitely excludes seed edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_dilate_ksize, bg_dilate_ksize))
    sure_bg = cv2.dilate(mask, kernel, iterations=1)

    # 3. Unknown region: boundaries where watershed must decide
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 4. Marker labeling: connected components on sure foreground
    _, markers = cv2.connectedComponents(sure_fg)

    # Add 1 to all labels so background is 1 instead of 0
    markers = markers + 1

    # Mark the unknown boundary zone as 0 (seeds for watershed flooding)
    markers[unknown == 255] = 0

    return markers, sure_fg, sure_bg, unknown


def apply_watershed_separation(
    image: np.ndarray,
    mask: np.ndarray,
    threshold_ratio: float = 0.4,
    min_area: float = 20.0,
    max_area: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Separates touching seeds using morphological distance transform + watershed.

    Args:
        image: Color image in BGR format (HxWxC, uint8).
        mask: Binary mask of seeds (HxW, uint8).
        threshold_ratio: Peak ratio for sure foreground marker extraction (0.1 to 0.9).
        min_area: Minimum area in pixels to filter out noise seeds.
        max_area: Optional maximum area filter.

    Returns:
        tuple[list[dict], list[dict], dict]:
            (accepted_seeds, rejected_seeds, watershed_debug_maps)
    """
    # Distance transform
    dist = apply_distance_transform(mask)

    # Markers
    markers, sure_fg, sure_bg, unknown = find_watershed_markers(
        dist, mask, threshold_ratio=threshold_ratio
    )

    # Ensure 3-channel color image for cv2.watershed
    if len(image.shape) == 2:
        img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        img_color = image.copy()

    # Apply cv2.watershed
    markers_copy = markers.copy()
    cv2.watershed(img_color, markers_copy)

    debug_maps = {
        "distance_transform": dist,
        "sure_fg": sure_fg,
        "sure_bg": sure_bg,
        "unknown": unknown,
        "markers_initial": markers,
        "markers_watershed": markers_copy,
    }

    # Extract separated objects
    # Note: in watershed output:
    #   -1 indicates boundary lines between regions
    #   1 is the background
    #   labels >= 2 are the segmented seed objects
    unique_labels = np.unique(markers_copy)
    accepted_seeds: List[Dict[str, Any]] = []
    rejected_seeds: List[Dict[str, Any]] = []

    seed_idx = 1
    for label in unique_labels:
        if label <= 1:
            # Skip background and boundary lines
            continue

        # Create binary mask for this single segmented seed
        seed_mask = np.zeros(mask.shape, dtype=np.uint8)
        seed_mask[markers_copy == label] = 255

        contours, _ = cv2.findContours(seed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Use the largest contour for this label
        largest_cnt = max(contours, key=cv2.contourArea)
        props = compute_contour_properties(largest_cnt, seed_idx)
        area = props["area"]

        is_accepted = area >= min_area
        if max_area is not None and area > max_area:
            is_accepted = False

        if is_accepted:
            props["id"] = seed_idx
            accepted_seeds.append(props)
            seed_idx += 1
        else:
            rejected_seeds.append(props)

    return accepted_seeds, rejected_seeds, debug_maps
