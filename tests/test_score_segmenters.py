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
        self.assertEqual([sc.side_of(m) for m in ("xl0_v10r_s1", "xl0_v10_s7", "xl0_v8", "xl0_v9_s42")],
                         [("refined", 1), ("fresh", 7), None, None])

    def test_a_saved_epoch_stands_for_its_seed_only_if_it_is_the_one_kept(self):
        self.assertEqual(sc.decoder_file("xl0_v10r_s42_e25"), "outputs/seg_epochs/xl0_v10r_s42/epoch_25.pt")
        self.assertEqual(sc.decoder_file("xl0_v10r_s42"), "models/seg/xl0_v10r_s42.pt")
        self.assertEqual([sc.side_of(m) for m in ("xl0_v10r_s42_e25", "xl0_v10_s123_e26")],
                         [("refined", 42), ("fresh", 123)])
        for m in ("xl0_v10r_s42", "xl0_v10r_s42_e17", "xl0_v10r_s7_e37"):
            self.assertIsNone(sc.side_of(m), m)
        rows = [{"epoch": e, "val_miou": 0.9 + e / 100, "neg_select_empty": 1.0, "score": 0.95} for e in range(3)]
        card = {"history": rows, "chosen": rows[1], "labels": "pass20"}
        self.assertIn("epoch  1 of  2  IoU 0.9100", sc.card_line("xl0_v10r_s42", card))
        self.assertIn("epoch  2 of  2  IoU 0.9200", sc.card_line("xl0_v10r_s42_e02", card))
        self.assertIn("not the epoch kept", sc.card_line("xl0_v10r_s42_e02", card))


if __name__ == "__main__":
    unittest.main()
