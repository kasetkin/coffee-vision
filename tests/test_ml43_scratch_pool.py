"""ML-43 P1: analysis/ml43/scratch_pool.py, the baseline side's scratch pool (ticket D8, D12).

On a made DVC cache and a made dvc.lock (never the real pool): the pool as the lock had it, minus the photos the
exclusion list names, its files byte for byte the cache's, its merge_manifest.json carrying the one segmenter every
session's segcrop_manifest.json names, and two segmenters refused.

    python -m unittest tests.test_ml43_scratch_pool
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from coffeecv.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("ml43_scratch_pool", REPO_ROOT / "analysis" / "ml43" / "scratch_pool.py")
sp = importlib.util.module_from_spec(_spec)
sys.modules["ml43_scratch_pool"] = sp
_spec.loader.exec_module(sp)

SEG_A = {"weights": "w.pt", "decoder": "models/seg/a.pt", "prompt": "box", "mask_select": "multi3", "keep_frac": 0.95,
         "fill_rgb": [124, 116, 104], "min_area_frac": 0.028521, "weights_sha256": "1" * 64, "decoder_sha256": "2" * 64}
SEG_B = {**SEG_A, "decoder": "models/seg/b.pt", "decoder_sha256": "3" * 64, "min_area_frac": 0.01745}


class MadeCache:
    """A DVC cache under `root` (files/md5 layout): file objects by their md5, folders as .dir listings."""

    def __init__(self, root: Path):
        self.root = root

    def put(self, data: bytes, suffix: str = "") -> str:
        md5 = hashlib.md5(data).hexdigest() + suffix
        obj = self.root / md5[:2] / md5[2:]
        obj.parent.mkdir(parents=True, exist_ok=True)
        obj.write_bytes(data)
        return md5

    def folder(self, files: dict[str, bytes]) -> str:
        listing = [{"md5": self.put(b), "relpath": rel} for rel, b in sorted(files.items())]
        return self.put(json.dumps(listing).encode(), ".dir")


def _segcrop_session(session: str, seg: dict) -> dict[str, bytes]:
    return {"segcrop_manifest.json": json.dumps({"session": session, "segmenter": seg}).encode(),
            "class_001__Kenya/segcrop_report.json": b"[]"}


class ScratchPool(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache = MadeCache(self.tmp / "cache")
        self.pool_files = {
            "class_001__Kenya/a__cropped.jxl": b"crop a",
            "class_001__Kenya/a__beanmask.png": b"mask a",
            "class_001__Kenya/b__cropped.jxl": b"crop b (a fallback: no mask)",
            "class_002__Peru/c__cropped.jxl": b"crop c",
            "class_002__Peru/c__beanmask.png": b"mask c",
            "class_002__Peru/d__cropped.jxl": b"crop d",
            "class_002__Peru/d__beanmask.png": b"mask d",
        }
        self.manifest = {"name": "pool", "sessions": ["s1", "s2"],
                         "per_class_counts": {"001": {"s1": 2}, "002": {"s1": 1, "s2": 2}}, "classes": 2,
                         "images": 4, "excluded": ["s2/class_002__Peru/old.jpg"]}
        self.write_exclude([("s2", "class_002__Peru", "old.jpg", "declined before"),
                            ("s2", "class_002__Peru", "c.jpg", "declined in P3"),
                            ("elsewhere", "class_001__Kenya", "x.jpg", "another pool's")])

    def lock(self, segs: dict[str, dict] | None = None) -> dict:
        segs = segs or {"s1": SEG_A, "s2": SEG_A}
        files = {**self.pool_files, "merge_manifest.json": json.dumps(self.manifest).encode()}
        stages = {"merge_segpool": {"outs": [{"path": "data/segcropped/pool", "md5": self.cache.folder(files)}]}}
        for s, seg in segs.items():
            stages[f"segcrop@{s}"] = {"outs": [{"path": f"data/segcropped/{s}",
                                                "md5": self.cache.folder(_segcrop_session(s, seg))}]}
        return {"stages": stages}

    def write_exclude(self, rows):
        self.exclude = self.tmp / "exclude.csv"
        with open(self.exclude, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["session", "class_folder", "file", "reason"])
            w.writerows(rows)

    def build(self, lock: dict | None = None) -> dict:
        return sp.build(lock or self.lock(), self.cache.root, sp.read_exclusions(self.exclude),
                        self.tmp / "out" / "pool", rev="madeRev")

    def test_an_excluded_photo_is_absent_and_the_rest_byte_identical(self):
        self.build()
        out = self.tmp / "out" / "pool"
        got = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
        want = {k: v for k, v in self.pool_files.items() if not k.startswith("class_002__Peru/c__")}
        self.assertEqual({k: v for k, v in got.items() if k != "merge_manifest.json"}, want)

    def test_the_manifest_lists_what_is_left_and_names_the_segmenter(self):
        m = self.build()
        on_disk = json.loads((self.tmp / "out" / "pool" / "merge_manifest.json").read_text())
        self.assertEqual(m, on_disk)
        self.assertEqual(on_disk["segmenter"], SEG_A)
        self.assertEqual(on_disk["images"], 3)
        self.assertEqual(on_disk["per_class_counts"], {"001": {"s1": 2}, "002": {"s1": 1, "s2": 1}})
        self.assertEqual(on_disk["excluded"], ["s2/class_002__Peru/c.jpg", "s2/class_002__Peru/old.jpg"])
        self.assertEqual(on_disk["scratch"]["rev"], "madeRev")

    def test_two_segmenters_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "segmenter"):
            self.build(self.lock({"s1": SEG_A, "s2": SEG_B}))
        self.assertFalse((self.tmp / "out" / "pool").exists())

    def test_an_exclusion_matching_no_crop_is_refused(self):
        self.write_exclude([("s1", "class_001__Kenya", "zzz.jpg", "no such photo")])
        with self.assertRaisesRegex(SystemExit, "zzz.jpg"):
            self.build()

    def test_a_pool_not_named_pool_or_already_there_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "named 'pool'"):
            sp.build(self.lock(), self.cache.root, set(), self.tmp / "out" / "pool2", rev="madeRev")
        (self.tmp / "out" / "pool").mkdir(parents=True)
        (self.tmp / "out" / "pool" / "stray").write_bytes(b"x")
        with self.assertRaisesRegex(SystemExit, "not empty"):
            self.build()

    def test_an_object_missing_from_the_cache_is_refused(self):
        lock = self.lock()
        md5 = hashlib.md5(b"crop d").hexdigest()
        (self.cache.root / md5[:2] / md5[2:]).unlink()
        with self.assertRaisesRegex(SystemExit, "not in the DVC cache"):
            self.build(lock)


if __name__ == "__main__":
    unittest.main()
