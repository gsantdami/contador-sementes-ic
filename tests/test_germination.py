"""Testes determinísticos do verificador, separados dos testes do contador."""

import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.germination.classifier import classify_seed
from src.germination.config import GermitestConfig
from src.germination.evaluation import evaluate, read_manifest
from src.germination.pipelines.germitest import GermitestPipeline
from src.germination.result import GerminationResult, SeedState, SeedStatus
from src.germination.seeds import SeedCandidate, detect_seed_cores
from src.germination.structures import Protrusion, measure_protrusions
from src.germination.visualization import make_focus_grid


class TestGermination(unittest.TestCase):
    def setUp(self):
        self.cfg = GermitestConfig()
        self.seed = SeedCandidate(1, 80, (20.0, 20.0), (15, 15, 11, 11), 10, 8, 0.9)

    def test_classification_and_uncertainty(self):
        germinated = classify_seed(self.seed, Protrusion(8, 20, False), False, self.cfg)
        self.assertEqual(germinated[0], SeedStatus.GERMINATED)
        self.assertEqual(classify_seed(self.seed, Protrusion(0, 0, False), False, self.cfg)[0],
                         SeedStatus.NOT_GERMINATED)
        self.assertEqual(classify_seed(self.seed, Protrusion(3, 5, False), False, self.cfg)[0],
                         SeedStatus.INCONCLUSIVE)
        self.assertEqual(classify_seed(self.seed, Protrusion(8, 20, True), False, self.cfg)[1],
                         "structure_shared_with_other_seed")
        self.assertEqual(classify_seed(self.seed, Protrusion(0, 0, False), True, self.cfg)[0],
                         SeedStatus.INCONCLUSIVE)
        self.assertEqual(classify_seed(self.seed, Protrusion(8, 1000, False), False, self.cfg)[1],
                         "structure_too_large_for_seed")
        self.seed.possible_cluster = True
        self.assertEqual(classify_seed(self.seed, Protrusion(8, 20, False), False, self.cfg)[1],
                         "possible_seed_cluster")

    def test_seed_core_filter_and_protrusion_assignment(self):
        mask = np.zeros((90, 110), np.uint8)
        cv2.circle(mask, (25, 40), 6, 255, -1)
        cv2.circle(mask, (80, 40), 6, 255, -1)
        labels, seeds, rejected = detect_seed_cores(mask, 20, 500, 4.5, 0.55, 2.2)
        self.assertEqual(len(seeds), 2)
        self.assertEqual(rejected, [])
        structure = mask.copy()
        cv2.line(structure, (30, 40), (46, 40), 255, 2)
        protrusions, owners, orphans = measure_protrusions(labels, 2, structure, 2, 20)
        self.assertGreater(protrusions[1].extent_px, 10)
        self.assertEqual(protrusions[2].area, 0)
        self.assertEqual(orphans, 0)
        self.assertEqual(int(owners[40, 43]), 1)

    def test_result_percentages_include_inconclusive_bounds(self):
        states = [SeedState(i, status, "test", (0, 0), (0, 0, 1, 1), 1, 1)
                  for i, status in enumerate((SeedStatus.GERMINATED,
                                               SeedStatus.NOT_GERMINATED,
                                               SeedStatus.INCONCLUSIVE), 1)]
        result = GerminationResult("germitest", states, [], 0, 1.0)
        self.assertEqual((result.germinated, result.not_germinated,
                          result.inconclusive, result.total), (1, 1, 1, 3))
        self.assertEqual(result.germination_percent, 50.0)
        self.assertAlmostEqual(result.germination_percent_bounds[0], 100 / 3)
        self.assertAlmostEqual(result.germination_percent_bounds[1], 200 / 3)
        empty = GerminationResult("germitest", [], [], 0, 1.0)
        self.assertIsNone(empty.germination_percent)
        self.assertIsNone(empty.germination_percent_bounds)

    def test_invalid_input_and_empty_image(self):
        pipeline = GermitestPipeline()
        with self.assertRaises(ValueError):
            pipeline.process(np.zeros((20, 20, 3), np.uint8))
        with self.assertRaises(ValueError):
            pipeline.process(np.zeros((100, 100), np.uint8))
        result = pipeline.process(np.full((160, 160, 3), 240, np.uint8))
        self.assertEqual(result.total, 0)
        self.assertIsNone(result.germination_percent)

    def test_germitest_pipeline_on_controlled_scene(self):
        image = np.full((220, 280, 3), 235, np.uint8)
        cv2.circle(image, (80, 110), 9, (30, 35, 45), -1)
        cv2.circle(image, (190, 110), 9, (30, 35, 45), -1)
        cv2.line(image, (197, 110), (221, 110), (120, 180, 220), 3)
        pipeline = GermitestPipeline(GermitestConfig(working_max_dimension=280))
        result = pipeline.process(image)
        self.assertEqual((result.germinated, result.not_germinated, result.total), (1, 1, 2))
        self.assertEqual(result.diagnostics["detected_seed_cores"], 2)
        self.assertEqual(result.visualization.shape, image.shape)
        self.assertIn("8. Estruturas nao atribuidas", result.intermediates)
        self.assertEqual(make_focus_grid(image, result.visualization, result.seeds).shape,
                         (440, 440, 3))

    def test_auto_mode_finds_pale_seed_and_root(self):
        image = np.full((220, 280, 3), 210, np.uint8)
        cv2.ellipse(image, (120, 110), (13, 8), 0, 0, 360, (125, 180, 220), -1)
        cv2.line(image, (131, 110), (159, 110), (170, 205, 225), 2)
        result = GermitestPipeline(GermitestConfig(working_max_dimension=280)).process(image)
        self.assertEqual(result.diagnostics["seed_mode_used"], "chromatic")
        self.assertEqual((result.germinated, result.total), (1, 1))

    def test_evaluation_manifest_rejects_split_leakage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            manifest = Path(directory) / "labels.csv"
            manifest.write_text(
                "image,original_id,split,germinated,not_germinated\n"
                "a.jpg,assay-1,development,1,2\n"
                "b.jpg,assay-1,test,1,2\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "splits diferentes"):
                read_manifest(manifest)

    def test_evaluation_separates_assay_and_split(self):
        class FixedPipeline:
            def __init__(self, result):
                self.result = result

            def process(self, _):
                return self.result

        result = GerminationResult("germitest", [
            SeedState(1, SeedStatus.GERMINATED, "test", (0, 0), (0, 0, 1, 1), 1, 1),
            SeedState(2, SeedStatus.NOT_GERMINATED, "test", (0, 0), (0, 0, 1, 1), 1, 1),
        ], [], 0, 1.0)
        rows = [{"image": "unused", "original_id": "one",
                 "split": "test", "germinated": 2, "not_germinated": 1}]
        report = evaluate(rows, {"germitest": FixedPipeline(result)})
        self.assertEqual(report["summary"], [{"split": "test",
                                              "images": 1, "mae_germinated": 1.0,
                                              "mae_not_germinated": 0.0}])


if __name__ == "__main__":
    unittest.main()
