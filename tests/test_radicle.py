import unittest

import cv2
import numpy as np

from src.germination.config import GermitestConfig
from src.germination.radicle import longest_path, trace_radicles
from src.germination.seeds import detect_seed_cores


class TestRootTracing(unittest.TestCase):
    def test_curved_length_exceeds_chord(self):
        curve = np.zeros((60, 60), np.uint8)
        cv2.ellipse(curve, (30, 30), (18, 18), 0, 0, 180, 1, 3)
        yy, xx = np.indices(curve.shape)
        length, _, tortuosity = longest_path(curve != 0, np.hypot(xx-48, yy-30))
        self.assertGreater(length, 45)
        self.assertGreater(tortuosity, 1.3)

    def test_contact_hysteresis_and_radius(self):
        core = np.zeros((90, 130), np.uint8)
        cv2.circle(core, (30, 45), 8, 255, -1)
        labels, seeds, _ = detect_seed_cores(core, 20, 500, 5, 0.5, 2)
        cfg = GermitestConfig()
        score = np.zeros(core.shape, np.float32)
        score[44:47, 38:120] = cfg.root_weak + 0.1
        score[30:33, 38:50] = 7  # componente separado
        valid = np.ones(core.shape, bool)
        _, owner, _, _ = trace_radicles(labels, seeds, score, valid, cfg)
        self.assertFalse(owner.any())
        score[44:47, 38:43] = 7
        _, owner, _, _ = trace_radicles(labels, seeds, score, valid, cfg)
        self.assertTrue(owner[45, 48])
        self.assertFalse(owner[31, 45])
        self.assertFalse(owner[45, 100])
