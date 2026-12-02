"""The guard's measurement of ADR 0016 (ticket ML-5 D16): `ood_eval` reads the segmenter dataset file
(labels/ml5/seg_dataset.yaml, schema in `seg_dataset.load_seg_dataset`) and reports, on its test split only,
negatives caught and positives refused at the fixed 0.5, the positives by source and by whether the
classifier's train split holds the same bytes, and beside them the segmenter's empty and empty-or-tiny mask
rate on the test negatives (D9, D22). Plain unittest, on tests/fixtures/ml5_seg_dataset.yaml with
hand-set scores; no model.

    python -m unittest tests.test_ood_guard_eval -v
"""
import hashlib
import tempfile
import unittest
from pathlib import Path

from coffeecv import ood_eval, seg_dataset

FIXTURE = Path(__file__).parent / "fixtures" / "ml5_seg_dataset.yaml"
NEG = "dataset/ood_negatives/2026-09__internet_proxy/empty_tray/empty_tray_00"
POOL = "dataset/2026-09-11__pixel/class_001__Ethiopia_Sidamo/PXL_20260911_10"
# Probe scores of the fixture's test photos; None = unmeasurable (classify_one refuses it). Train and
# validation photos are absent, so scoring one raises KeyError.
M = ood_eval.Measured
SEG = {NEG + "1.jpg": M(0.99, empty=True, empty_or_tiny=True),      # the segmenter found nothing
       NEG + "2.jpg": M(0.5, empty=False, empty_or_tiny=True)}      # a mask under seg_min_area_frac
SCORES = {
    NEG + "1.jpg": 0.99,
    NEG + "2.jpg": 0.5,                    # on the boundary: not caught, the probe refuses above 0.5
    "dataset/ood_negatives/user_realworld/20260910_195601.jpg": None,
    POOL + "0000000.jpg": 0.01,            # trained on
    POOL + "0100000.jpg": 0.7,             # trained on
    POOL + "0200000.jpg": 0.6,
    "dataset/segmenter_positives/PXL_20260911_100100000.jpg": 0.2,   # byte copy of a trained pool photo
    "dataset/segmenter_positives/PXL_20261001_120000000.jpg": 0.55,
    "dataset/ood_positives_internet/internet_beans/internet_beans_001.jpg": None,
}
TRAINED = {hashlib.sha256((POOL + s).encode()).hexdigest() for s in ("0000000.jpg", "0100000.jpg")}


class TestTestSplitReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        photos = seg_dataset.load_seg_dataset(FIXTURE)
        cls.report = ood_eval.guard_report(photos, lambda path: SEG.get(path, M(SCORES[path])), TRAINED,
                                           min_area_frac=0.083)

    def test_negatives_caught(self):
        self.assertEqual(self.report["threshold"], 0.5)
        self.assertEqual(self.report["negatives"]["all"], {"n": 3, "caught": 2, "unmeasurable": 1})
        self.assertEqual(self.report["negatives"]["by_batch"],
                         {"2026-09__internet_proxy": {"n": 2, "caught": 1, "unmeasurable": 0},
                          "user_realworld": {"n": 1, "caught": 1, "unmeasurable": 1}})

    def test_the_segmenters_empty_and_empty_or_tiny_rate_on_test_negatives(self):
        seg = self.report["negatives"]["segmenter"]
        self.assertEqual(seg["all"], {"n": 3, "empty": 1, "empty_or_tiny": 2, "unknown": 1})
        self.assertEqual(seg["by_batch"], {"2026-09__internet_proxy": {"n": 2, "empty": 1, "empty_or_tiny": 2,
                                                                       "unknown": 0},
                                           "user_realworld": {"n": 1, "empty": 0, "empty_or_tiny": 0, "unknown": 1}})
        self.assertEqual(self.report["min_area_frac"], 0.083)
        text = ood_eval.format_report(self.report)
        self.assertIn("segmenter on the test negatives", text)
        self.assertIn("empty mask: 1/3", text)
        self.assertIn("empty or tiny (area < 0.083): 2/3", text)

    def test_positives_refused_by_source_and_by_whether_the_classifier_trained_on_them(self):
        pos = self.report["positives"]
        self.assertEqual(pos["pool"], {"trained": {"n": 2, "refused": 1, "unmeasurable": 0},
                                       "not_trained": {"n": 1, "refused": 1, "unmeasurable": 0}})
        self.assertEqual(pos["segmenter_positive"], {"trained": {"n": 1, "refused": 0, "unmeasurable": 0},
                                                     "not_trained": {"n": 1, "refused": 1, "unmeasurable": 0}})
        self.assertEqual(pos["internet_positive"], {"trained": {"n": 0, "refused": 0, "unmeasurable": 0},
                                                    "not_trained": {"n": 1, "refused": 1, "unmeasurable": 1}})
        self.assertEqual(pos["all"], {"trained": {"n": 3, "refused": 1, "unmeasurable": 0},
                                      "not_trained": {"n": 3, "refused": 3, "unmeasurable": 1}})

    def test_only_the_test_split_is_scored(self):
        self.assertEqual({r["path"] for r in self.report["per_photo"]}, set(SCORES))

    def test_the_printout_names_every_count(self):
        text = ood_eval.format_report(self.report)
        self.assertIn("negatives caught at 0.5: 2/3", text)
        self.assertIn("  user_realworld: 1/1", text)
        self.assertIn("not trained on", text)


class TestLoadSegDataset(unittest.TestCase):
    ENTRY = "- path: {path}\n  sha256: {sha}\n  source: {source}\n  split: {split}\n  group: g\n{extra}"

    def load(self, *entries: dict) -> list[dict]:
        body = "photos:\n" + "".join(self.ENTRY.format(**{"path": "dataset/x.jpg", "sha": "a" * 64,
                                                            "source": "pool", "split": "test", "extra": "",
                                                            **e}) for e in entries)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "seg_dataset.yaml"
            f.write_text(body)
            return seg_dataset.load_seg_dataset(f)

    def test_reads_the_fixture(self):
        photos = seg_dataset.load_seg_dataset(FIXTURE)
        self.assertEqual(len(photos), 15)
        self.assertEqual({p["source"] for p in photos},
                         {"negative", "pool", "segmenter_positive", "internet_positive"})

    def test_refuses_what_the_schema_forbids(self):
        cases = {"an unknown source": [{"source": "ood_positive"}],
                 "a split not written out": [{"split": "val"}],
                 "a negative without its batch": [{"source": "negative"}],
                 "a short sha256": [{"sha": "abc"}],
                 "a path twice": [{}, {"sha": "b" * 64}]}
        for name, entries in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.load(*entries)



class TestCacheKey(unittest.TestCase):
    """A cached forward pass is the photo through one checkpoint *and one serving path*: the segmenter, its
    threshold and the patch geometry come from the config, and ML-40 P6 runs the same checkpoint with another
    segmenter (--config). A hit across configs would be silent."""

    def setUp(self):
        from dataclasses import replace
        from coffeecv.config import RunConfig
        self.replace = replace
        self.cfg = replace(RunConfig.from_params_yaml(), crop_method="segment")
        self.key = lambda cfg: ood_eval.cache_key(Path("c"), "ab" * 32, cfg, 40, True, Path("p/photo.jxl"))

    def test_the_same_config_reads_the_same_entry(self):
        self.assertEqual(self.key(self.cfg), self.key(self.replace(self.cfg)))

    def test_another_segmenter_or_threshold_reads_another_entry(self):
        for change in ({"seg_decoder": "models/seg/other.pt", "seg_decoder_sha256": "0" * 64},
                       {"seg_min_area_frac": 0.017},
                       {"patch_crop_size": self.cfg.patch_crop_size + 1}):
            with self.subTest(change=change):
                self.assertNotEqual(self.key(self.cfg), self.key(self.replace(self.cfg, **change)))

    def test_the_key_names_the_checkpoint_patches_tta_and_photo(self):
        k = self.key(self.cfg)
        self.assertEqual(k.parent, Path("c"))
        self.assertTrue(k.name.startswith("v5_abababababab_40_1_photo_"), k.name)


if __name__ == "__main__":
    unittest.main()
