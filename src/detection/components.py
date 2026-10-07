"""Module responsible for detecting seed objects via Connected Components and Contours.

Computes geometric descriptors for each detected object (area, bounding box,
centroid, perimeter, circularity, aspect ratio) enabling explainable filtering.
"""

from typing import Optional, List, Dict, Any, Tuple
import math
import cv2
import numpy as np


def compute_contour_properties(contour: np.ndarray, obj_id: int) -> Dict[str, Any]:
    """Computes geometric descriptors from a 2D contour.

    Args:
        contour: OpenCV contour array (shape Nx1x2).
        obj_id: Integer identifier for this object.

    Returns:
        dict: Geometric features of the contour.
    """
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    x, y, w, h = cv2.boundingRect(contour)

    # Moments for centroid
    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx = float(x + w / 2.0)
        cy = float(y + h / 2.0)

    # Circularity: 4 * pi * Area / (Perimeter^2) (1.0 for a perfect circle)
    circularity = (4.0 * math.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    aspect_ratio = float(w) / float(h) if h > 0 else 0.0

    return {
        "id": obj_id,
        "area": area,
        "perimeter": perimeter,
        "bbox": (int(x), int(y), int(w), int(h)),
        "centroid": (cx, cy),
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "contour": contour,
    }


def detect_seeds_contours(
    mask: np.ndarray,
    min_area: float = 20.0,
    max_area: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Detects seed regions by extracting external contours from binary mask.

    Args:
        mask: Binary mask (0 background, 255 foreground).
        min_area: Minimum area in pixels to be considered a seed (filters small noise).
        max_area: Optional maximum area in pixels (filters page borders or large artifacts).

    Returns:
        tuple[list[dict], list[dict]]: (accepted_seeds, rejected_objects)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    seed_idx = 1
    for cnt in contours:
        props = compute_contour_properties(cnt, seed_idx)
        area = props["area"]

        is_accepted = area >= min_area
        if max_area is not None and area > max_area:
            is_accepted = False

        if is_accepted:
            props["id"] = seed_idx
            accepted.append(props)
            seed_idx += 1
        else:
            rejected.append(props)

    return accepted, rejected


def detect_seeds_connected_components(
    mask: np.ndarray,
    connectivity: int = 8,
    min_area: float = 20.0,
    max_area: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray]:
    """Detects seed regions using Connected Components Labeling (cv2.connectedComponentsWithStats).

    Args:
        mask: Binary mask (0 background, 255 foreground).
        connectivity: Pixel connectivity (4 or 8).
        min_area: Minimum area filter.
        max_area: Optional maximum area filter.

    Returns:
        tuple[list[dict], list[dict], np.ndarray]:
            (accepted_seeds, rejected_objects, labeled_image)
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=connectivity
    )

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    seed_idx = 1
    # Label 0 is background; iterate objects from 1 to num_labels - 1
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = float(stats[label, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[label][0]), float(centroids[label][1])

        obj_data = {
            "id": seed_idx,
            "label": label,
            "area": area,
            "bbox": (x, y, w, h),
            "centroid": (cx, cy),
            "aspect_ratio": float(w) / float(h) if h > 0 else 0.0,
        }

        is_accepted = area >= min_area
        if max_area is not None and area > max_area:
            is_accepted = False

        if is_accepted:
            obj_data["id"] = seed_idx
            accepted.append(obj_data)
            seed_idx += 1
        else:
            rejected.append(obj_data)

    return accepted, rejected, labels
