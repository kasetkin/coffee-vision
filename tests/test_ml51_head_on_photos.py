"""analysis/ml51/head_on_photos.py: a head's answers on pool crops, by serving's own path (ticket ML-51 P1)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coffeecv import crop_io
from coffeecv.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("head_on_photos", REPO_ROOT / "analysis/ml51/head_on_photos.py")
hop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hop)


class TestPoolPhoto(unittest.TestCase):
    def test_the_crop_and_its_mask_are_what_patches_are_drawn_from(self):
        """Nothing is segmented again: the pool's crop and mask go in as they are; no mask means a fallback."""
        rgb = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            crop = Path(d) / crop_io.crop_name("a")
            crop_io.write_crop(rgb, crop)
            seg = hop.pool_photo(crop)
            np.testing.assert_array_equal(seg.rgb, rgb)
            self.assertIsNone(seg.mask)
            self.assertTrue(seg.seg_fallback)
            from PIL import Image
            mask = np.zeros((60, 80), bool)
            mask[10:50, 10:70] = True
            Image.fromarray(mask).save(crop_io.mask_path(crop))
            seg = hop.pool_photo(crop)
            np.testing.assert_array_equal(seg.mask, mask)
            self.assertFalse(seg.seg_fallback)


class TestRow(unittest.TestCase):
    def entry(self, *ranked, verdict="predicted"):
        return {"verdict": verdict, "ranked": [(c, c, p) for c, p in ranked], "ood": {"probe": 0.1}}

    def test_a_withheld_top_class_is_kept_raw_and_answered_with_nothing(self):
        r = hop.row("a", "Nicaragua", self.entry(("Nicaragua", 0.7), ("Kenya", 0.3)), frozenset({"Nicaragua"}))
        self.assertEqual((r["top"], r["answer"], r["share"]), ("Nicaragua", "", "0.7000"))
        self.assertEqual((r["second"], r["true_share"]), ("Kenya", "0.7000"))

    def test_another_top_class_is_the_answer(self):
        r = hop.row("a", "Kenya", self.entry(("Peru", 0.6), ("Kenya", 0.4)), frozenset({"Nicaragua"}))
        self.assertEqual((r["top"], r["answer"], r["true_share"]), ("Peru", "Peru", "0.4000"))

    def test_a_refused_photo_has_no_answer(self):
        r = hop.row("a", "Kenya", self.entry(("Kenya", 0.9), ("Peru", 0.1), verdict="REFUSED (out of distribution)"), frozenset())
        self.assertEqual((r["top"], r["answer"]), ("Kenya", ""))
        r = hop.row("a", "Kenya", {"verdict": "REFUSED (unmeasurable)", "error": "x"}, frozenset())
        self.assertEqual((r["top"], r["answer"], r["true_share"]), ("", "", ""))


class TestReport(unittest.TestCase):
    def test_counts_are_per_country_with_the_raw_top_class(self):
        rows = [{"photo": "a", "true": "Kenya", "top": "Kenya", "answer": "Kenya"},
                {"photo": "b", "true": "Kenya", "top": "Ethiopia", "answer": "Ethiopia"},
                {"photo": "c", "true": "Nicaragua", "top": "Nicaragua", "answer": ""}]
        text = hop.report(rows)
        self.assertRegex(text, r"Kenya +2 +1 +1 +0 .*Ethiopia 1")
        self.assertRegex(text, r"Nicaragua +1 +1 +0 +1")
        self.assertRegex(text, r"all +3 +2 +1 +1")


class TestPhotoList(unittest.TestCase):
    def test_a_photo_missing_from_the_pool_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d)
            for c in ("class_002__Kenya_AA", "class_019__Nicaragua_Macucane"):
                (pool / c).mkdir()
                (pool / c / crop_io.crop_name("a")).touch()
            (pool / "class_002__Kenya_AA" / crop_io.crop_name("b")).touch()
            got = hop.find(pool, ["dataset/s/class_002__Kenya_AA/a.jpg", "dataset/s/class_002__Kenya_AA/b.HEIC"])
            self.assertEqual([p.parent.name for p in got], ["class_002__Kenya_AA"] * 2)
            other = hop.find(pool, ["dataset/s/class_002__Kenya_Other_Name/b.HEIC"])     # one folder name per class
            self.assertEqual(other, [got[1]])
            with self.assertRaisesRegex(SystemExit, "not in the pool"):
                hop.find(pool, ["dataset/s/class_002__Kenya_AA/c.jpg"])


if __name__ == "__main__":
    unittest.main()
