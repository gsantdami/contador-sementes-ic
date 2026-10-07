"""Module responsible for visual inspection, debugging, and academic reporting.

Renders detected seeds, centroids, contours, numbers, and generates multi-panel
grids of intermediate pipeline stages for transparent, explainable analysis.
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np


def draw_seed_detections(
    image: np.ndarray,
    seeds: List[Dict[str, Any]],
    draw_contours: bool = True,
    draw_bboxes: bool = True,
    draw_centroids: bool = True,
    draw_labels: bool = True,
    seed_color: tuple[int, int, int] = (0, 255, 0),        # Green for contours
    bbox_color: tuple[int, int, int] = (255, 100, 0),      # Blue for bbox
    centroid_color: tuple[int, int, int] = (0, 0, 255),    # Red for centroid
    text_color: tuple[int, int, int] = (255, 255, 255),    # White text
) -> np.ndarray:
    """Renders seed annotations over the original image.

    Args:
        image: Original BGR image (HxWxC).
        seeds: List of accepted seed dictionaries with 'bbox', 'centroid', 'id', etc.
        draw_contours: Whether to draw perimeter contours.
        draw_bboxes: Whether to draw bounding boxes.
        draw_centroids: Whether to mark centroid coordinates.
        draw_labels: Whether to label each seed with its identifier number.

    Returns:
        np.ndarray: Annotated BGR visualization image.
    """
    canvas = image.copy()
    if len(canvas.shape) == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1

    for seed in seeds:
        seed_id = seed.get("id", 0)
        cx, cy = seed.get("centroid", (0, 0))
        cx, cy = int(cx), int(cy)

        # 1. Draw contour
        if draw_contours and "contour" in seed and seed["contour"] is not None:
            cv2.drawContours(canvas, [seed["contour"]], -1, seed_color, 2)

        # 2. Draw bounding box
        if draw_bboxes and "bbox" in seed:
            x, y, w, h = seed["bbox"]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), bbox_color, 1)

        # 3. Draw centroid dot
        if draw_centroids:
            cv2.circle(canvas, (cx, cy), 3, centroid_color, -1)

        # 4. Draw identification label badge
        if draw_labels:
            label_text = str(seed_id)
            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
            tx = max(0, cx - tw // 2)
            ty = max(th + 2, cy - 6)

            # Draw small black background badge for high contrast
            cv2.rectangle(
                canvas,
                (tx - 2, ty - th - 2),
                (tx + tw + 2, ty + baseline),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                canvas,
                label_text,
                (tx, ty),
                font,
                font_scale,
                text_color,
                thickness,
                lineType=cv2.LINE_AA,
            )

    # Add summary banner in upper-left corner
    summary_text = f"Total Seeds: {len(seeds)}"
    cv2.rectangle(canvas, (10, 10), (190, 42), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        summary_text,
        (18, 33),
        font,
        0.65,
        (0, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )

    return canvas


def _ensure_bgr_uint8(img: np.ndarray) -> np.ndarray:
    """Helper to convert any single-channel or float image to 3-channel uint8 BGR."""
    if img.dtype == np.float32 or img.dtype == np.float64:
        # Distance transform or normalized float: map to 0-255 with colormap
        norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        u8 = norm.astype(np.uint8)
        return cv2.applyColorMap(u8, cv2.COLORMAP_JET)

    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return img.copy()


def create_pipeline_summary_grid(
    stage_images: Dict[str, np.ndarray],
    cell_width: int = 400,
    cell_height: int = 300,
    cols: int = 3,
) -> np.ndarray:
    """Assembles a multi-panel collage of intermediate pipeline steps.

    Permits visual validation of:
        - Original
        - Grayscale / Preprocessed
        - Segmentation Mask
        - Morphologically Cleaned Mask
        - Distance Transform / Markers (if watershed used)
        - Final Detections

    Args:
        stage_images: Dictionary mapping title string -> image array.
        cell_width: Width of each tile in pixels.
        cell_height: Height of each tile in pixels.
        cols: Number of columns in the grid.

    Returns:
        np.ndarray: Combined summary image (HxWxC).
    """
    items = list(stage_images.items())
    if not items:
        return np.zeros((cell_height, cell_width, 3), dtype=np.uint8)

    num_items = len(items)
    rows = (num_items + cols - 1) // cols

    grid_h = rows * cell_height
    grid_w = cols * cell_width
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX

    for idx, (title, img) in enumerate(items):
        r = idx // cols
        c = idx % cols

        bgr = _ensure_bgr_uint8(img)
        resized = cv2.resize(bgr, (cell_width, cell_height), interpolation=cv2.INTER_AREA)

        # Draw title banner on cell
        cv2.rectangle(resized, (0, 0), (cell_width, 28), (30, 30, 30), -1)
        cv2.putText(
            resized,
            title,
            (10, 19),
            font,
            0.55,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

        y_start = r * cell_height
        y_end = y_start + cell_height
        x_start = c * cell_width
        x_end = x_start + cell_width

        grid[y_start:y_end, x_start:x_end] = resized

    return grid


def create_comparison_image(
    original: np.ndarray,
    annotated: np.ndarray,
    target_height: int = 600,
) -> np.ndarray:
    """Creates a side-by-side comparison between original and annotated detection image.

    Args:
        original: Original BGR input image.
        annotated: Detected seeds overlay image.
        target_height: Uniform display height.

    Returns:
        np.ndarray: Side-by-side image.
    """
    orig_bgr = _ensure_bgr_uint8(original)
    annot_bgr = _ensure_bgr_uint8(annotated)

    # Scale maintaining aspect ratio
    h, w = orig_bgr.shape[:2]
    aspect = w / h if h > 0 else 1.0
    new_w = int(target_height * aspect)

    res_orig = cv2.resize(orig_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)
    res_annot = cv2.resize(annot_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)

    return np.hstack([res_orig, res_annot])
