import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from experiments.pilot_evaluation import count_error, infer_region, inside_roi, match, predict, select_region
from experiments.pilot_model import PAIRED, annotated_end, paired_ends, quantile_ranks
from experiments.pilot_views import append_view
from experiments.pilot_review import apply_decisions
from experiments.pilot_vision import measure_candidates, measure_clean_radicle
from experiments.pilot_contrast import FEATURES, contrast_score, fit_contrast


class PilotTests(unittest.TestCase):
    def test_tip_contrast_is_independent_of_seed_orientation(self):
        paper = dict.fromkeys(FEATURES, 0.)
        tip = dict(paper, ridge_tip=5.)
        positive = dict(ends=[paper, tip], ref="germinated")
        negative = dict(ends=[paper, paper], ref="not_germinated")
        rules = fit_contrast([positive, negative])
        scores = contrast_score(rules, [positive, dict(ends=[tip, paper]), negative])
        self.assertEqual(scores[0], scores[1])
        self.assertGreater(scores[0], scores[2])

    def test_reviewer_can_restore_a_missed_seed_and_reject_an_artifact(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            items = {"photo": [dict(id=1, initial="artifact", review=True),
                               dict(id=2, initial="germinated", review=True),
                               dict(initial="not_germinated", review=False)],
                     "blank": []}
            (directory/"itens.json").write_text(json.dumps(items))
            answers = directory/"decisoes.csv"
            answers.write_text("id,decisao\n1,G\n")
            with self.assertRaisesRegex(ValueError, "Faltam"):
                apply_decisions(directory)
            answers.write_text("id,decisao\n1,G\n2,X\n")
            rows = apply_decisions(directory)
            self.assertEqual((rows[0]["germinated"], rows[0]["not_germinated"], rows[0]["total"]), (1, 1, 2))
            self.assertEqual(rows[1]["total"], 0)

    def test_comparison_of_ends_reverses_with_the_seed_axis(self):
        ends = [dict.fromkeys(PAIRED, 2.), dict.fromkeys(PAIRED, 5.)]
        forward = paired_ends({"ends": ends})
        reverse = paired_ends({"ends": ends[::-1]})
        self.assertEqual(forward[0]["pair_root8"], reverse[1]["pair_root8"])
        self.assertEqual(forward[0]["pair_root8"], -forward[1]["pair_root8"])

    def test_rank_uses_saved_training_range_on_new_images(self):
        knots = np.array([[2.], [4.], [6.]])
        np.testing.assert_allclose(quantile_ranks(np.array([[0.], [4.], [10.]]), knots),
                                   [[0.], [.5], [1.]])

    def test_each_view_can_match_a_seed_only_once(self):
        def candidate(x):
            return dict(x=x, y=20, edge=5)

        groups = []
        append_view(groups, [candidate(50)])
        append_view(groups, [candidate(51), candidate(55), candidate(100)])
        self.assertEqual([len(g["views"]) for g in groups], [2, 1, 1])
        self.assertEqual([g["x"] for g in groups], [50, 55, 100])

    @patch("experiments.pilot_model.predict_scores")
    def test_fusion_counts_each_seed_once_and_uses_its_own_views(self, scores):
        scores.return_value = (np.array([.9, .8, .7]), np.array([.1, .7, .2]))
        groups = [dict(x=3, y=4, edge=3, views=[{}, {}]),
                  dict(x=30, y=40, edge=7, views=[{}])]
        result = predict({"version": 2, "germinated_threshold": .35}, groups)
        self.assertEqual([obj["status"] for obj in result], ["germinated", "inconclusive"])
        self.assertEqual([obj["root_score"] for obj in result], [.4, .2])

    def test_image_acceptance(self):
        self.assertEqual(count_error(0, 0), (0, None, True))
        self.assertEqual(count_error(0, 1), (1, None, False))
        self.assertFalse(count_error(9, 8)[2])
        self.assertEqual(count_error(10, 9), (1, 10., True))

    def test_one_annotation_cannot_match_two_candidates(self):
        candidates = [{"x": 40, "y": 60}, {"x": 42, "y": 60}]
        ref = {"x": 20, "y": 30}
        self.assertEqual(match(candidates, [ref], 2), {0: ref})
        self.assertEqual(match(candidates, [{"x": 5, "y": 8}], 2), {})

    def test_direction_is_only_for_annotated_radicle(self):
        candidate = {"axis_x": 1., "axis_y": 0.}
        self.assertEqual(annotated_end("awns at right; white radicle at left", candidate), 0)
        self.assertIsNone(annotated_end("white curved radicle", candidate))

    def test_region_uses_original_pixel_centers(self):
        self.assertTrue(inside_roi(10, 20, (10, 20, 30, 40)))
        self.assertFalse(inside_roi(40, 21, (10, 20, 30, 40)))
        self.assertTrue(inside_roi(45, 60, None))

    def test_blank_and_touching_light_appendage(self):
        paper = np.full((180, 240, 3), 160, np.uint8)
        self.assertEqual(measure_candidates(paper), [])
        self.assertEqual(predict({"body": {}, "tip": {}}, []), [])
        cv2.ellipse(paper, (110, 90), (24, 4), 0, 0, 360, (15, 23, 37), -1)
        cv2.line(paper, (135, 90), (146, 82), (210, 225, 232), 3)
        items = measure_candidates(paper)
        self.assertEqual(len(items), 1)
        self.assertEqual(len(items[0]["ends"]), 2)
        self.assertGreater(max(end["root8"] for end in items[0]["ends"]), 8)

    @patch("cv2.destroyWindow")
    @patch("cv2.selectROI")
    def test_mouse_selection_in_resized_preview(self, select, destroy):
        photo = np.zeros((1000, 2000, 3), np.uint8)
        select.return_value = (10, 20, 50, 80)
        self.assertEqual(select_region(photo), [20, 40, 100, 160])
        select.return_value = (0, 0, 0, 0)
        self.assertIsNone(select_region(photo))
        self.assertEqual(destroy.call_count, 2)

    def test_clean_radicle_ignores_forked_dark_awns_and_detects_bright_root(self):
        paper = np.full((180, 240, 3), 165, np.uint8)
        # Semente apenas com duas aristas escuras (fenda de papel entre elas não é radícula)
        cv2.ellipse(paper, (70, 90), (22, 3), 0, 0, 360, (18, 22, 30), -1)
        cv2.line(paper, (92, 88), (104, 85), (30, 35, 45), 1)
        cv2.line(paper, (92, 92), (104, 95), (30, 35, 45), 1)
        # Semente com radícula clara (mais clara que a semente e que o papel)
        cv2.ellipse(paper, (170, 90), (22, 3), 0, 0, 360, (18, 22, 30), -1)
        cv2.line(paper, (192, 90), (206, 94), (215, 222, 226), 3)
        cands = measure_candidates(paper)
        measure_clean_radicle(paper, cands)
        by_x = sorted(cands, key=lambda c: c["x"])
        self.assertEqual(len(by_x), 2)
        self.assertEqual(by_x[0]["clean_radicle"], 0.0)
        self.assertGreater(by_x[1]["clean_radicle"], 4.0)

    def test_infer_region_supports_roi_and_commercial_chromatic_seeds(self):
        image = np.full((260, 360, 3), 212, np.uint8)
        # Semente amarelada fora da ROI (não deve entrar na contagem)
        cv2.ellipse(image, (60, 70), (13, 8), 0, 0, 360, (125, 180, 220), -1)
        cv2.line(image, (72, 70), (98, 70), (175, 210, 228), 2)
        # Semente amarelada germinada dentro da ROI selecionada
        cv2.ellipse(image, (210, 150), (13, 8), 0, 0, 360, (125, 180, 220), -1)
        cv2.line(image, (222, 150), (250, 150), (232, 236, 238), 3)
        mode, objs, rad_px = infer_region(image, [150, 100, 150, 110], {"version": 1, "body": {}, "tip": {}})
        self.assertEqual(mode, "comercial_germitest")
        self.assertEqual(len(objs), 1)
        self.assertEqual(objs[0]["status"], "germinated")
        self.assertGreater(len(rad_px), 0)


if __name__ == "__main__":
    unittest.main()
