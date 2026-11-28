import unittest

import cv2
import numpy as np

from src.germination.config import GermitestConfig
from src.germination.pipelines.germitest import GermitestPipeline


class PaleSeedTest(unittest.TestCase):
    def test_white_bodies_on_sloping_paper_with_fiber(self):
        gray = np.tile(np.linspace(198, 224, 280, dtype=np.uint8), (220, 1))
        cv2.line(gray, (25, 60), (240, 77), 240, 1)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        pipeline = GermitestPipeline(GermitestConfig(working_max_dimension=280))
        self.assertEqual(pipeline.process(image).total, 0)
        for center in [(83, 120), (180, 130)]:
            cv2.ellipse(image, center, (12, 7), 10, 0, 360, (240, 240, 240), -1)
        result = pipeline.process(image)
        self.assertEqual((result.total, result.germinated), (2, 0))
        cv2.line(image, (191, 131), (215, 138), (240, 240, 240), 2)
        result = pipeline.process(image)
        self.assertEqual((result.total, result.germinated), (2, 1))

    def test_bright_radicle_on_yellow_seed_is_not_counted_as_second_seed(self):
        image = np.full((220, 280, 3), 205, np.uint8)
        # Semente amarelada (menor L*) com radícula branca mais clara (maior L*) anexada
        cv2.ellipse(image, (130, 120), (14, 8), 0, 0, 360, (120, 178, 215), -1)
        cv2.ellipse(image, (152, 112), (9, 4), -20, 0, 360, (232, 235, 238), -1)
        cv2.line(image, (141, 117), (164, 108), (232, 235, 238), 3)
        pipeline = GermitestPipeline(GermitestConfig(working_max_dimension=280))
        result = pipeline.process(image, roi_rect=[60, 60, 160, 120])
        self.assertEqual((result.total, result.germinated), (1, 1))
