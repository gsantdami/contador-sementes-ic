"""Pipeline de verificação de germinação em papel germitest.

Etapas (cada uma em um módulo próprio, resultados intermediários preservados):

    Imagem
      -> redimensionamento p/ resolução de trabalho      (io.py)
      -> mapas de diferença vs. fundo local do papel       (color.py)
      -> ROI do papel + exclusão de objetos estranhos      (roi.py)
      -> núcleos das sementes (área/forma)                 (seeds.py)
      -> estruturas anexadas e medida da protrusão         (structures.py)
      -> classificação G / N / inconclusiva                (classifier.py)
      -> contagens, percentuais e visualização             (result.py, visualization.py)
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.germination.classifier import classify_seed
from src.germination.color import compute_difference_maps
from src.germination.config import GermitestConfig
from src.germination.io import load_bgr, resize_to_max, validate_bgr
from src.germination.result import GerminationResult, SeedState
from src.germination.roi import detect_exclusions, detect_paper_roi
from src.germination.seeds import detect_unified_seeds
from src.germination.radicle import ridge_response, trace_radicles
from src.germination.visualization import add_legend, draw_germination_overlay, make_steps_grid


def _to_u8(x: np.ndarray, gain: float) -> np.ndarray:
    return np.clip(x * gain, 0, 255).astype(np.uint8)


class GermitestPipeline:
    assay_type = "germitest"

    def __init__(self, config: Optional[GermitestConfig] = None):
        self.config = config or GermitestConfig()

    def process(
        self,
        image_input: Union[str, Path, np.ndarray],
        roi_rect: Optional[Sequence[int]] = None,
    ) -> GerminationResult:
        cfg = self.config
        if isinstance(image_input, (str, Path)):
            original = load_bgr(image_input)
        elif isinstance(image_input, np.ndarray):
            original = image_input
        else:
            raise TypeError(f"Tipo de entrada não suportado: {type(image_input)}")
        validate_bgr(original)
        bgr, scale = resize_to_max(original, cfg.working_max_dimension)
        h_im, w_im = bgr.shape[:2]

        # 1. Diferença em relação ao fundo do papel
        maps = compute_difference_maps(bgr, cfg.background_kernel)

        # 2. ROI do papel (interseccionada com a área selecionada pelo usuário, se houver) e objetos estranhos
        paper_roi = detect_paper_roi(
            bgr, cfg.paper_max_saturation, cfg.paper_min_value,
            cfg.paper_close_px, cfg.paper_margin_px, maps=maps,
        )
        if roi_rect is not None:
            rx, ry, rw, rh = (int(round(v * scale)) for v in roi_rect)
            rx, ry = max(0, rx), max(0, ry)
            rx2, ry2 = min(w_im, rx + max(1, rw)), min(h_im, ry + max(1, rh))
            rect_mask = np.zeros((h_im, w_im), np.uint8)
            rect_mask[ry:ry2, rx:rx2] = 255
            overlap = cv2.bitwise_and(rect_mask, paper_roi)
            roi = overlap if np.count_nonzero(overlap) >= 0.15 * max(1, np.count_nonzero(rect_mask)) else rect_mask
        else:
            roi = paper_roi
        exclusion, _ = detect_exclusions(maps, roi, cfg.seed_dark_threshold, cfg.max_seed_area,
                                         cfg.bright_object_lightness, cfg.bright_object_min_area,
                                         cfg.exclusion_dilate_px)

        # 3. Núcleos das sementes e plântulas desenvolvidas (detecção unificada)
        seed_labels, seeds, rejected, cand, shaved, mode_used = detect_unified_seeds(
            maps, roi, exclusion, cfg, bgr=bgr,
        )

        # 4. Estruturas anexadas
        ridge = ridge_response(maps, cfg.root_scales, shaved)
        pale_labels = set()
        for seed in seeds:
            x, y, w, h = seed.bbox
            crop = np.s_[y:y+h, x:x+w]
            core = seed_labels[crop] == seed.label
            if np.median(maps.darkness[crop][core]) < cfg.seed_dark_threshold:
                pale_labels.add(seed.label)
        pale_ridge = ridge_response(maps, cfg.root_scales, shaved, pale=True) if pale_labels else None
        protrusions, owner_img, struct, evidence = trace_radicles(
            seed_labels, seeds, ridge, (roi > 0) & (exclusion == 0), cfg,
            pale_labels=pale_labels, pale_response=pale_ridge)
        union = ((struct > 0) | (seed_labels > 0)).astype(np.uint8)
        _, regions, stats, _ = cv2.connectedComponentsWithStats(union)
        attached = np.unique(regions[seed_labels > 0])
        large = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= cfg.orphan_min_area)
        orphans = len(np.setdiff1d(large[large > 0], attached))

        # 5. Proximidade da borda da ROI / exclusões
        invalid = ((roi == 0) | (exclusion > 0)).astype(np.uint8)
        dist_invalid = cv2.distanceTransform(np.where(invalid > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)

        # 6. Classificação
        states = []
        for s in seeds:
            prot = protrusions[s.label]
            x, y, w, h = s.bbox
            local = seed_labels[y:y + h, x:x + w] == s.label
            near_border = float(dist_invalid[y:y + h, x:x + w][local].min()) <= cfg.border_guard_px
            touches_frame = (x <= 1 or y <= 1 or x + w >= w_im - 1 or y + h >= h_im - 1)
            if touches_frame and s.area < 400:
                from src.germination.result import SeedStatus
                status = SeedStatus.INCONCLUSIVE
                reason = "clipped_by_image_border"
                ratio = (evidence[s.label]["geodesic_px"] if s.label in evidence else prot.extent_px) / max(s.length_px, 1.0)
            else:
                status, reason, ratio = classify_seed(s, prot, near_border, cfg, evidence[s.label])
            states.append(SeedState(
                id=s.label, status=status, reason=reason, centroid=s.centroid, bbox=s.bbox,
                root_evidence=evidence[s.label], area=s.area, length_px=s.length_px, protrusion_extent_px=prot.extent_px,
                protrusion_ratio=ratio, protrusion_area=prot.area, shared_structure=prot.shared,
            ))

        result = GerminationResult(
            assay_type=self.assay_type, seeds=states, rejected_candidates=rejected,
            unassigned_structures=orphans, scale=scale,
        )
        result.diagnostics = {
            "paper_roi_fraction": round(float(np.count_nonzero(roi)) / roi.size, 4),
            "excluded_fraction": round(float(np.count_nonzero(exclusion)) / roi.size, 4),
            "seed_candidate_pixels": int(np.count_nonzero(cand)),
            "detected_seed_cores": len(seeds),
            "seed_mode_used": mode_used,
            "root_method": "local_ridge_geodesic",
        }
        if not np.any(roi):
            result.warnings.append("paper_roi_empty")
        if orphans:
            result.warnings.append("unassigned_structures_present")
        if not seeds and orphans:
            result.warnings.append("no_seeds_but_unassigned_structures")

        # 7. Visualização / intermediários
        overlay = draw_germination_overlay(bgr, states, seed_labels, owner_img, roi, exclusion)
        overlay = add_legend(overlay, [
            f"G={result.germinated}  N={result.not_germinated}  ?={result.inconclusive}  total={result.total}",
            "verde=G vermelho=N amarelo=inconclusiva ciano=protrusao",
        ])
        result.visualization = overlay
        result.intermediates = {
            "1. Original": bgr,
            "2. Darkness (x4)": _to_u8(maps.darkness, 4),
            "3. Chroma (x8)": _to_u8(maps.chroma, 8),
            "4. ROI papel / exclusoes": np.where(exclusion > 0, 128, roi).astype(np.uint8),
            "5. Candidatos a semente": cand,
            "6. Nucleos de sementes": (seed_labels > 0).astype(np.uint8) * 255,
            "7. Estruturas (mascara fraca)": struct,
            "8. Estruturas nao atribuidas": ((struct > 0) & (owner_img == 0) & (seed_labels == 0)).astype(np.uint8) * 255,
            "9. Cristas locais (x20)": _to_u8(ridge, 20),
            "Radiculas separadas": ((owner_img > 0) & (seed_labels == 0)).astype(np.uint8) * 255,
            "10. Resultado": overlay,
        }
        if pale_ridge is not None:
            result.intermediates["Contraste claro com o papel (x4)"] = _to_u8(maps.lightness, 4)
            result.intermediates["Cristas para nucleos claros (x20)"] = _to_u8(pale_ridge, 20)
        return result

    def steps_grid(self, result: GerminationResult) -> np.ndarray:
        return make_steps_grid(result.intermediates)
