"""Testa o preparo das imagens e a correção da iluminação."""

import unittest
import numpy as np
import cv2

from src.image.preprocessing import (
    to_grayscale,
    reduce_noise,
    normalize_illumination,
    estimate_background_surface,
    resize_image,
    preprocess_image,
)


class TestPreprocessing(unittest.TestCase):
    def test_resize_image(self):
        img = np.zeros((1200, 1600, 3), dtype=np.uint8)
        resized, scale = resize_image(img, max_dimension=800)
        self.assertEqual(resized.shape[1], 800)
        self.assertEqual(resized.shape[0], 600)
        self.assertEqual(scale, 0.5)

        no_resize, scale_1 = resize_image(img, max_dimension=2000)
        self.assertEqual(no_resize.shape, img.shape)
        self.assertEqual(scale_1, 1.0)

    def test_background_illumination_normalization(self):
        h, w = 150, 200
        grad = np.tile(np.linspace(120, 200, w, dtype=np.uint8), (h, 1))
        
        cv2.circle(grad, (100, 75), 10, 30, -1)

        norm = normalize_illumination(grad, method="background")
        
        self.assertGreater(int(norm[75, 20]), 230)
        self.assertGreater(int(norm[75, 180]), 230)
        
        self.assertLess(int(norm[75, 100]), 100)


if __name__ == "__main__":
    unittest.main()
