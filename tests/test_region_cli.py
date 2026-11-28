import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from src import main as counter
from src.germination import main as germination
from src.germination.io import save_image


class RegionCliTest(unittest.TestCase):
    def test_both_modes_apply_the_selected_rectangle(self):
        image = np.full((320, 1280, 3), 235, np.uint8)
        for x in (65, 150, 235):
            cv2.circle(image, (x, 100), 10, (30, 35, 45), -1)
        roi = [20, 30, 130, 140]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            photo = out / "foto.png"
            save_image(photo, image)
            pipeline = counter.SeedCounterPipeline(counter.PipelineConfig())
            with patch("src.main.select_region", return_value=roi):
                result = counter.process_single_image(photo, pipeline, out, interactive=True)
            self.assertEqual(result.count, 1)
            self.assertEqual(result.mask.shape[:2], (140, 130))
            self.assertEqual(json.loads((out / "foto_metrics.json").read_text())["roi"], roi)
            args = ["--input", str(photo), "--output", tmp, "--roi", "20", "30", "115", "140"]
            self.assertEqual(germination.main(args), 0)
            report = json.loads((out / "foto_germination.json").read_text(encoding="utf-8"))
            self.assertEqual(report["roi"], [20, 30, 115, 140])
            self.assertEqual(report["total"], 1)
