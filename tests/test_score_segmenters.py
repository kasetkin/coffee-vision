"""analysis/ml47/score_segmenters.py (ticket ML-47 P2): several decoders on one encoding, and what counts as lost."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.ml47 import score_segmenters as sc
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.segment_beans import BeanSegmenter, named_params
from tests._tiers import real_data

MODELS = ("xl0_v8", "xl0_v7r_s123")
WEIGHTS = REPO_ROOT / "models_pretrained" / RunConfig.from_params_yaml().seg_ft["weights"]
HAVE = WEIGHTS.exists() and all((REPO_ROOT / sc.decoder_file(m)).exists() for m in MODELS)


@real_data
@unittest.skipUnless(HAVE, "needs the XL0 weights and two decoders")
class SharedEncoding(unittest.TestCase):
    def test_each_decoder_gives_the_mask_it_gives_alone(self):
        yy, xx = np.mgrid[:300, :420]
        rng = np.random.default_rng(0)
        photo = np.full((300, 420, 3), 210, np.uint8)
        photo[(yy - 150) ** 2 + (xx - 200) ** 2 < 90 ** 2] = (110, 70, 40)
        photo = np.clip(photo + rng.normal(0, 12, photo.shape), 0, 255).astype(np.uint8)
        together = sc.ManyDecoders({m: sc.decoder_file(m) for m in MODELS}).masks(photo)
        for m in MODELS:
            alone = BeanSegmenter(named_params(m, RunConfig.from_params_yaml().seg_mask_select))
            self.assertTrue(np.array_equal(together[m][0], alone.predict_mask(photo)), m)
            self.assertEqual(together[m][1], alone.pred_iou)


class Outcome(unittest.TestCase):
    def test_a_bean_photo_is_lost_without_a_usable_mask_or_over_a_wrong_area(self):
        for area, iou, want in ((0.0, 0.0, "no usable mask"), (0.0174, 0.9, "no usable mask"), (0.01745, 0.9, ""),
                                (0.3, 0.49, "wrong area"), (0.3, 0.5, ""), (0.3, None, "")):
            self.assertEqual(sc.outcome({"area": area, "iou": iou}, False, 0.01745), want)

    def test_a_negative_is_masked_from_the_threshold(self):
        for area, want in ((0.0, ""), (0.0174, ""), (0.01745, "masked")):
            self.assertEqual(sc.outcome({"area": area, "iou": None}, True, 0.01745), want)

    def test_the_sides_by_name(self):
        self.assertEqual([sc.side_of(m) for m in ("xl0_v10r_s42", "xl0_v10_s7", "xl0_v8", "xl0_v9_s42")],
                         [("refined", 42), ("fresh", 7), None, None])


if __name__ == "__main__":
    unittest.main()
