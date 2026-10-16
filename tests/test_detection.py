"""Unit tests for seed detection and watershed separation algorithms.
"""

import unittest
import numpy as np
import cv2

from src.detection.components import (
    detect_seeds_contours,
    detect_seeds_connected_components,
)
from src.detection.watershed import (
    apply_distance_transform,
    apply_watershed_separation,
)


class TestDetection(unittest.TestCase):
    def test_detect_seeds_contours(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Draw 3 separated circular seeds
        cv2.circle(mask, (25, 25), 8, 255, -1)
        cv2.circle(mask, (75, 25), 8, 255, -1)
        cv2.circle(mask, (50, 75), 8, 255, -1)

        accepted, rejected = detect_seeds_contours(mask, min_area=20.0)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(len(rejected), 0)

    def test_area_filtering(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Draw 1 real seed and 1 tiny noise speck
        cv2.circle(mask, (30, 30), 10, 255, -1)
        cv2.circle(mask, (80, 80), 1, 255, -1)  # Area ~ 1-5 px

        accepted, rejected = detect_seeds_contours(mask, min_area=20.0)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)

    def test_watershed_separation(self):
        # Create image with two touching seeds
        img = np.full((100, 100, 3), 240, dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)

        # Draw two overlapping circles
        cv2.circle(mask, (40, 50), 12, 255, -1)
        cv2.circle(mask, (60, 50), 12, 255, -1)
        # Corresponding dark pixels on image
        img[mask == 255] = [30, 30, 30]

        accepted, rejected, debug = apply_watershed_separation(
            img, mask, threshold_ratio=0.6, min_area=20.0
        )
        self.assertEqual(len(accepted), 2)

    def test_elongated_seed_not_split(self):
        """Verifies that an elongated seed (like Bidens pilosa) is not split into multiple pieces."""
        img = np.full((120, 120, 3), 240, dtype=np.uint8)
        mask = np.zeros((120, 120), dtype=np.uint8)

        # Draw 1 long thin seed with slight width variations (simulating Bidens pilosa)
        cv2.line(mask, (25, 20), (25, 90), 255, thickness=8)
        # Small bumps/ribs along the shaft
        cv2.circle(mask, (25, 35), 5, 255, -1)
        cv2.circle(mask, (25, 75), 5, 255, -1)

        # Draw 2 other separated seeds so has_population is True
        cv2.circle(mask, (70, 35), 8, 255, -1)
        cv2.circle(mask, (70, 85), 8, 255, -1)

        img[mask == 255] = [30, 30, 30]

        accepted, rejected, debug = apply_watershed_separation(
            img, mask, threshold_ratio=0.35, min_area=15.0
        )
        # Should count exactly 3 seeds (1 elongated + 2 round), NOT 4 or 5
        self.assertEqual(len(accepted), 3)


if __name__ == "__main__":
    unittest.main()
