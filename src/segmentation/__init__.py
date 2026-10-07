"""Image segmentation module: thresholding and morphological post-processing.
"""

from .threshold import (
    apply_otsu_threshold,
    apply_adaptive_threshold,
    apply_fixed_threshold,
    segment_seeds,
)
from .morphology import (
    apply_opening,
    apply_closing,
    clean_mask,
    fill_holes,
)

__all__ = [
    "apply_otsu_threshold",
    "apply_adaptive_threshold",
    "apply_fixed_threshold",
    "segment_seeds",
    "apply_opening",
    "apply_closing",
    "clean_mask",
    "fill_holes",
]
