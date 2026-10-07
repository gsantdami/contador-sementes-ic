"""Unit tests for the SeedCounter filtering and statistics logic.
"""

import unittest
from src.counting.counter import SeedCounter


class TestCounter(unittest.TestCase):
    def test_seed_counter_filtering(self):
        candidates = [
            {"id": 1, "area": 150.0, "circularity": 0.8},
            {"id": 2, "area": 10.0, "circularity": 0.5},   # Under min_area
            {"id": 3, "area": 250.0, "circularity": 0.85},
            {"id": 4, "area": 2000.0, "circularity": 0.9}, # Over max_area
        ]

        counter = SeedCounter(min_area=50.0, max_area=1000.0)
        res = counter.count(candidates)

        self.assertEqual(res.count, 2)
        self.assertEqual(len(res.rejected), 2)
        self.assertAlmostEqual(res.statistics["mean_area"], 200.0)
        self.assertEqual(res.statistics["min_area"], 150.0)
        self.assertEqual(res.statistics["max_area"], 250.0)


if __name__ == "__main__":
    unittest.main()
