"""Module responsible for separating touching/grouped seeds using Watershed.

Implements the classical mathematical morphology pipeline:
    Binary Mask
        ↓
    Distance Transform (Euclidean distance to closest boundary)
        ↓
    Sure Foreground Detection (Local peaks / adaptive ratio per component)
        ↓
    Sure Background Identification (Dilation)
        ↓
    Unknown Boundary Zone
        ↓
    Marker Labeling
        ↓
    Watershed Segmentation (Inverted distance topography)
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

    Generates sure foreground markers adaptively per connected component to prevent
    larger seed clusters from dominating smaller isolated seeds.

    Args:
        dist_transform: Distance transform matrix (float32).
        mask: Cleaned binary mask (uint8, 0 or 255).
        threshold_ratio: Fraction of component max distance required to count as seed center.
                         Lower values split more; higher values merge.
        bg_dilate_ksize: Kernel size for sure background dilation.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            (markers, sure_fg, sure_bg, unknown_zone)
    """
    max_val = float(dist_transform.max())
    if max_val == 0:
        markers = np.zeros(mask.shape, dtype=np.int32)
        empty_u8 = np.zeros(mask.shape, dtype=np.uint8)
        return markers, empty_u8, empty_u8, empty_u8

    # 1. Sure foreground markers: calculated per connected component
    num_comp, comp_labels, c_stats, _ = cv2.connectedComponentsWithStats(mask)
    comp_areas = [c_stats[i, cv2.CC_STAT_AREA] for i in range(1, num_comp) if c_stats[i, cv2.CC_STAT_AREA] >= 10]
    median_area = float(np.median(comp_areas)) if comp_areas else 1.0

    sure_fg = np.zeros_like(mask)
    has_population = len(comp_areas) >= 3

    for c in range(1, num_comp):
        c_area = float(c_stats[c, cv2.CC_STAT_AREA])
        if c_area < 8.0:
            continue

        c_mask = (comp_labels == c)
        c_dist = dist_transform * c_mask
        c_max = float(c_dist.max())
        if c_max <= 0:
            continue

        # Extract geometric dimensions to identify elongated seeds (e.g. Bidens pilosa)
        cnts, _ = cv2.findContours(c_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect = cv2.minAreaRect(cnts[0]) if cnts else ((0.0, 0.0), (0.0, 0.0), 0.0)
        dim = sorted(rect[1])
        w, l = dim[0], dim[1]
        aspect = (l / max(w, 0.001)) if w > 0 else 1.0

        # Determine if single seed:
        # 1. Compact/round seed: c_area <= 1.35 * median_area
        # 2. Elongated seed (Bidens pilosa): high aspect ratio (>= 3.5), narrow width (<= 16px),
        #    and area <= 1.65 * median_area (accounting for natural length variance)
        is_single = False
        if has_population:
            if c_area <= 1.35 * median_area:
                is_single = True
            elif aspect >= 3.5 and w <= 16.0 and c_area <= 1.65 * median_area:
                is_single = True

        if is_single:
            # Enforce single peak marker for single seed to prevent over-splitting along elongated shaft
            comp_sure = (c_dist >= (0.75 * c_max)).astype(np.uint8) * 255
            n_sub, sub_labels = cv2.connectedComponents(comp_sure)
            if n_sub > 2:
                # Retain only the most prominent peak marker for single seeds
                s_areas = [np.count_nonzero(sub_labels == lbl) for lbl in range(1, n_sub)]
                best_l = 1 + int(np.argmax(s_areas))
                comp_sure = (sub_labels == best_l).astype(np.uint8) * 255
        else:
            # Touching cluster candidate: sweep threshold ratios to match physical seed count
            exp_seeds = max(2, int(np.round(c_area / median_area)))
            max_seeds = max(2, int(np.ceil(1.35 * c_area / median_area)))

            best_sure = None
            best_score = -999

            ratios = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35]
            for r in ratios:
                cand_sure = (c_dist >= (r * c_max)).astype(np.uint8) * 255
                n_sub, sub_labels, sub_stats, _ = cv2.connectedComponentsWithStats(cand_sure)

                # Filter sub-pixel marker noise
                min_m_area = 4 if median_area >= 50.0 else 1
                valid_labels = [s for s in range(1, n_sub) if sub_stats[s, cv2.CC_STAT_AREA] >= min_m_area]
                n_valid = len(valid_labels)

                if 2 <= n_valid <= max_seeds:
                    score = 10 - abs(n_valid - exp_seeds)
                    if score > best_score:
                        best_score = score
                        best_sure = np.isin(sub_labels, valid_labels).astype(np.uint8) * 255
                elif n_valid == 1 and best_sure is None:
                    best_sure = cand_sure

            if best_sure is None:
                eff_ratio = min(threshold_ratio, 0.40) if has_population else threshold_ratio
                best_sure = (c_dist >= (eff_ratio * c_max)).astype(np.uint8) * 255

            comp_sure = best_sure

        sure_fg = cv2.bitwise_or(sure_fg, comp_sure)

    # 2. Sure background: dilate mask so background definitely excludes seed edges
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_dilate_ksize, bg_dilate_ksize))
    sure_bg = cv2.dilate(mask, kernel_bg, iterations=2)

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
    # 1. Distance transform
    dist = apply_distance_transform(mask)

    # 2. Markers
    markers, sure_fg, sure_bg, unknown = find_watershed_markers(
        dist, mask, threshold_ratio=threshold_ratio
    )

    # 3. Topography landscape: Inverted distance transform ensures watershed ridges
    # form along geometric narrowings/bottlenecks between touching seeds
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    dist_inverted = 255 - dist_norm
    topography = cv2.cvtColor(dist_inverted, cv2.COLOR_GRAY2BGR)

    # Apply cv2.watershed on inverted distance topography
    markers_ws = markers.copy()
    cv2.watershed(topography, markers_ws)

    # Reassign -1 watershed boundary lines to neighboring valid seeds inside the mask
    labeled_seeds = markers_ws.copy()
    labeled_seeds[labeled_seeds <= 1] = 0

    kernel_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for _ in range(2):
        dilated = cv2.dilate(labeled_seeds.astype(np.uint16), kernel_fill).astype(np.int32)
        unassigned = (labeled_seeds == 0) & (mask == 255)
        labeled_seeds[unassigned] = dilated[unassigned]

    debug_maps = {
        "distance_transform": dist,
        "sure_fg": sure_fg,
        "sure_bg": sure_bg,
        "unknown": unknown,
        "markers_initial": markers,
        "markers_watershed": labeled_seeds,
    }

    # Determine effective minimum area adaptively when dealing with larger seed populations
    # (prevents debris/shadow noise specks from being counted as independent seeds)
    num_comp, _, c_stats, _ = cv2.connectedComponentsWithStats(mask)
    comp_areas = [c_stats[i, cv2.CC_STAT_AREA] for i in range(1, num_comp) if c_stats[i, cv2.CC_STAT_AREA] >= 10]
    median_area = float(np.median(comp_areas)) if comp_areas else min_area
    has_population = len(comp_areas) >= 3
    effective_min_area = max(min_area, 0.20 * median_area) if has_population else min_area

    # Extract separated objects
    unique_labels = np.unique(labeled_seeds)
    accepted_seeds: List[Dict[str, Any]] = []
    rejected_seeds: List[Dict[str, Any]] = []

    seed_idx = 1
    for label in unique_labels:
        if label <= 1:
            continue

        seed_mask = (labeled_seeds == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(seed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        largest_cnt = max(contours, key=cv2.contourArea)
        props = compute_contour_properties(largest_cnt, seed_idx)
        area = props["area"]

        is_accepted = area >= effective_min_area
        if max_area is not None and area > max_area:
            is_accepted = False

        if is_accepted:
            props["id"] = seed_idx
            accepted_seeds.append(props)
            seed_idx += 1
        else:
            rejected_seeds.append(props)

    return accepted_seeds, rejected_seeds, debug_maps
