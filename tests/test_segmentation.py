"""Testa a separação das sementes do fundo e a limpeza da máscara."""

import unittest
import numpy as np
import cv2

from src.segmentation.threshold import (
    apply_otsu_threshold,
    apply_adaptive_threshold,
    apply_fixed_threshold,
    segment_seeds,
)
from src.segmentation.morphology import (
    apply_opening,
    apply_closing,
    fill_holes,
    clean_mask,
)


class TestSegmentation(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((100, 100), 240, dtype=np.uint8)
        cv2.circle(self.gray, (50, 50), 15, 30, -1)

    def test_otsu_threshold(self):
        mask, t_val = apply_otsu_threshold(self.gray, inverse=True)
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[10, 10], 0)
        self.assertGreaterEqual(t_val, 30)
        self.assertLess(t_val, 240)

    def test_fixed_threshold(self):
        mask = apply_fixed_threshold(self.gray, thresh_value=127, inverse=True)
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[10, 10], 0)

    def test_adaptive_threshold(self):
        mask = apply_adaptive_threshold(self.gray, block_size=71, c=10.0, inverse=True)
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[10, 10], 0)

    def test_morphological_opening_removes_noise(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10, 10] = 255
        cv2.circle(mask, (30, 30), 8, 255, -1)

        cleaned = apply_opening(mask, ksize=3)
        self.assertEqual(cleaned[10, 10], 0)
        self.assertEqual(cleaned[30, 30], 255)

    def test_fill_holes(self):
        mask = np.zeros((60, 60), dtype=np.uint8)
        cv2.circle(mask, (30, 30), 12, 255, -1)
        mask[30, 30] = 0

        filled = fill_holes(mask)
        self.assertEqual(filled[30, 30], 255)

    def test_clear_border_artifacts(self):
        from src.segmentation.morphology import clear_border_artifacts
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 10, 255, -1)
        mask[:5, :5] = 255

        cleaned = clear_border_artifacts(mask, margin=1)
        self.assertEqual(cleaned[50, 50], 255)
        self.assertEqual(cleaned[0, 0], 0)


if __name__ == "__main__":
    unittest.main()
