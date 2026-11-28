"""Gera imagens de teste com sementes escuras sobre papel claro."""

from pathlib import Path
from typing import Tuple, List, Dict, Any
import numpy as np
import cv2


def generate_synthetic_seed_image(
    width: int = 800,
    height: int = 600,
    seed_count: int = 25,
    include_touching: bool = True,
    include_noise_specks: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, int, List[Dict[str, Any]]]:
    """Gera uma imagem de teste com sementes escuras sobre papel claro."""
    rng = np.random.default_rng(seed)

    bg_base = rng.integers(235, 245, size=(height, width, 3), dtype=np.uint8)
    texture = rng.normal(0, 3, size=(height, width, 3)).astype(np.int16)
    canvas = np.clip(bg_base.astype(np.int16) + texture, 0, 255).astype(np.uint8)

    y_coords, x_coords = np.ogrid[:height, :width]
    center_y, center_x = height / 2.0, width / 2.0
    dist_sq = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2
    max_dist_sq = center_x ** 2 + center_y ** 2
    vignette = 1.0 - 0.08 * (dist_sq / max_dist_sq)
    canvas = np.clip(canvas * vignette[..., np.newaxis], 0, 255).astype(np.uint8)

    seeds_meta: List[Dict[str, Any]] = []
    current_count = 0

    margin = 50

    def draw_seed(center_xy, axes_hw, angle_deg, color_val):
        """Desenha uma semente na imagem de teste."""
        nonlocal canvas
        cx, cy = int(center_xy[0]), int(center_xy[1])
        cv2.ellipse(
            canvas,
            (cx, cy),
            axes_hw,
            angle_deg,
            0,
            360,
            color_val,
            -1,
            lineType=cv2.LINE_AA,
        )

    if include_touching and seed_count >= 5:
        cluster1_x = rng.integers(margin + 50, width // 2)
        cluster1_y = rng.integers(margin + 50, height // 2)

        ax1 = (int(rng.integers(14, 18)), int(rng.integers(9, 13)))
        deg1 = float(rng.integers(0, 180))
        c1 = (int(rng.integers(25, 45)), int(rng.integers(20, 40)), int(rng.integers(20, 35)))
        draw_seed((int(cluster1_x), int(cluster1_y)), ax1, deg1, c1)
        current_count += 1
        seeds_meta.append({"id": current_count, "type": "touching", "center": (int(cluster1_x), int(cluster1_y))})

        offset_dist = ax1[0] + 8
        cluster2_x = cluster1_x + offset_dist
        cluster2_y = cluster1_y + int(rng.integers(-4, 5))
        ax2 = (int(rng.integers(13, 17)), int(rng.integers(8, 12)))
        deg2 = float(rng.integers(0, 180))
        c2 = (int(rng.integers(25, 45)), int(rng.integers(20, 40)), int(rng.integers(20, 35)))
        draw_seed((int(cluster2_x), int(cluster2_y)), ax2, deg2, c2)
        current_count += 1
        seeds_meta.append({"id": current_count, "type": "touching", "center": (int(cluster2_x), int(cluster2_y))})

    occupied_centers = [m["center"] for m in seeds_meta]

    while current_count < seed_count:
        cand_x = int(rng.integers(margin, width - margin))
        cand_y = int(rng.integers(margin, height - margin))

        too_close = False
        for ocx, ocy in occupied_centers:
            if np.hypot(cand_x - ocx, cand_y - ocy) < 45:
                too_close = True
                break

        if too_close:
            continue

        axes = (int(rng.integers(12, 19)), int(rng.integers(8, 13)))
        angle = float(rng.integers(0, 180))
        color = (
            int(rng.integers(20, 50)),
            int(rng.integers(20, 45)),
            int(rng.integers(20, 40)),
        )

        draw_seed((cand_x, cand_y), axes, angle, color)
        current_count += 1
        occupied_centers.append((cand_x, cand_y))
        seeds_meta.append({"id": current_count, "type": "isolated", "center": (cand_x, cand_y)})

    if include_noise_specks:
        for _ in range(8):
            noise_x = int(rng.integers(margin // 2, width - margin // 2))
            noise_y = int(rng.integers(margin // 2, height - margin // 2))
            noise_color = (
                int(rng.integers(50, 90)),
                int(rng.integers(50, 90)),
                int(rng.integers(50, 90)),
            )
            cv2.circle(canvas, (noise_x, noise_y), int(rng.integers(1, 2)), noise_color, -1)

    return canvas, current_count, seeds_meta
