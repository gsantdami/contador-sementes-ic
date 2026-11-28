"""Reúne as etapas de detecção e contagem de sementes."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import numpy as np

from src.image.loader import load_image
from src.image.preprocessing import preprocess_image
from src.segmentation.threshold import segment_seeds
from src.segmentation.morphology import clean_mask
from src.detection.components import detect_seeds_contours, detect_seeds_connected_components
from src.detection.watershed import apply_watershed_separation
from src.counting.counter import SeedCounter, CountingResult
from src.visualization.draw import draw_seed_detections, create_pipeline_summary_grid


@dataclass
class PipelineConfig:
    apply_blur: bool = True
    blur_method: str = "gaussian"
    blur_ksize: int = 5
    normalize_light: bool = True
    norm_method: str = "background"
    max_dimension: Optional[int] = None

    segmentation_method: str = "otsu"
    fixed_thresh: int = 127
    adaptive_block_size: int = 51
    adaptive_c: float = 12.0
    invert_threshold: bool = True

    use_morphology: bool = True
    open_ksize: int = 3
    close_ksize: int = 3
    fill_holes: bool = True
    clear_borders: bool = True

    use_watershed: bool = False
    watershed_ratio: float = 0.35
    detection_strategy: str = "contours"

    min_area: float = 15.0
    max_area: Optional[float] = None
    min_circularity: float = 0.0


@dataclass
class PipelineResult:
    count: int
    seeds: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    mask: np.ndarray
    visualization: np.ndarray
    summary_grid: np.ndarray
    intermediates: Dict[str, np.ndarray]
    counting_result: CountingResult
    config: PipelineConfig

    def summary(self) -> str:
        """Resume o resultado da contagem."""
        lines = [
            "=" * 50,
            "SEED COUNTER PIPELINE EXECUTION SUMMARY",
            "=" * 50,
            f"Segmentation Method: {self.config.segmentation_method.upper()}",
            f"Watershed Separation: {'ENABLED' if self.config.use_watershed else 'DISABLED'}",
            f"Min Area Filter: {self.config.min_area} px",
            "-" * 50,
            self.counting_result.summary(),
            "=" * 50,
        ]
        return "\n".join(lines)


class SeedCounterPipeline:

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.counter = SeedCounter(
            min_area=self.config.min_area,
            max_area=self.config.max_area,
            min_circularity=self.config.min_circularity,
        )

    def process(self, image_input: Union[str, Path, np.ndarray]) -> PipelineResult:
        """Executa as etapas de contagem em uma imagem."""
        if isinstance(image_input, (str, Path)):
            original_bgr = load_image(image_input)
        elif isinstance(image_input, np.ndarray):
            original_bgr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        if self.config.max_dimension is not None:
            from src.image.preprocessing import resize_image
            working_bgr, _ = resize_image(original_bgr, max_dimension=self.config.max_dimension)
        else:
            working_bgr = original_bgr.copy()

        intermediates: Dict[str, np.ndarray] = {
            "1. Original": working_bgr.copy(),
        }

        norm_light = self.config.normalize_light
        if self.config.segmentation_method == "adaptive" and self.config.norm_method == "background":
            norm_light = False

        preprocessed_gray, prep_history = preprocess_image(
            working_bgr,
            apply_blur=self.config.apply_blur,
            blur_method=self.config.blur_method,
            blur_ksize=self.config.blur_ksize,
            normalize_light=norm_light,
            norm_method=self.config.norm_method,
        )
        intermediates["2. Grayscale"] = prep_history.get("grayscale", preprocessed_gray)
        if "normalized" in prep_history:
            intermediates["3. Illumination Normalized"] = prep_history["normalized"]
        if "blurred" in prep_history:
            intermediates["4. Preprocessed (Blurred)"] = prep_history["blurred"]

        raw_mask, seg_info = segment_seeds(
            preprocessed_gray,
            method=self.config.segmentation_method,
            fixed_thresh=self.config.fixed_thresh,
            adaptive_block_size=self.config.adaptive_block_size,
            adaptive_c=self.config.adaptive_c,
            inverse=self.config.invert_threshold,
        )
        intermediates["5. Binary Mask (Threshold)"] = raw_mask.copy()

        if self.config.use_morphology:
            clean_binary_mask, morph_history = clean_mask(
                raw_mask,
                open_ksize=self.config.open_ksize,
                close_ksize=self.config.close_ksize,
                fill_internal_holes=self.config.fill_holes,
                clear_borders=self.config.clear_borders,
            )
            intermediates["6. Morphological Clean"] = clean_binary_mask.copy()
        else:
            clean_binary_mask = raw_mask.copy()

        if self.config.use_watershed:
            accepted_candidates, rejected_candidates, ws_debug = apply_watershed_separation(
                working_bgr,
                clean_binary_mask,
                threshold_ratio=self.config.watershed_ratio,
                min_area=self.config.min_area,
                max_area=self.config.max_area,
            )
            intermediates["7. Distance Transform"] = ws_debug["distance_transform"]
            intermediates["8. Watershed Markers"] = (ws_debug["sure_fg"]).astype(np.uint8)
        else:
            if self.config.detection_strategy == "components":
                accepted_candidates, rejected_candidates, labels = detect_seeds_connected_components(
                    clean_binary_mask,
                    min_area=self.config.min_area,
                    max_area=self.config.max_area,
                )
                intermediates["7. Components Map"] = (labels * (255 // max(1, labels.max()))).astype(np.uint8)
            else:
                accepted_candidates, rejected_candidates = detect_seeds_contours(
                    clean_binary_mask,
                    min_area=self.config.min_area,
                    max_area=self.config.max_area,
                )

        counting_result = self.counter.count(accepted_candidates)
        all_rejected = rejected_candidates + counting_result.rejected

        annotated_overlay = draw_seed_detections(working_bgr, counting_result.seeds)
        intermediates["Final Detections"] = annotated_overlay.copy()

        summary_grid = create_pipeline_summary_grid(intermediates)

        return PipelineResult(
            count=counting_result.count,
            seeds=counting_result.seeds,
            rejected=all_rejected,
            mask=clean_binary_mask,
            visualization=annotated_overlay,
            summary_grid=summary_grid,
            intermediates=intermediates,
            counting_result=counting_result,
            config=self.config,
        )
