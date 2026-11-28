import unittest

import numpy as np

from src.germination.visualization import add_count_header


class GerminationHeaderTest(unittest.TestCase):
    def test_header_preserves_photo_and_displays_each_count(self):
        for width in (100, 1280):
            image = np.full((64, width, 3), 200, dtype=np.uint8)
            base = add_count_header(image, 0, 0, 0)
            np.testing.assert_array_equal(base[-64:, :width], image)
            for counts in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                marked = add_count_header(image, *counts)
                self.assertFalse(np.array_equal(base[:-64], marked[:-64]))
