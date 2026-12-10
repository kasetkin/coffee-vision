"""ML-43 P1: analysis/ml43/review_items.py, D5's crop review items after the re-crop.

On made masks in a made data/segcropped and a made DVC cache at "before" (never the real pool): a photo whose
mask in the frame is the same (IoU 1.0) is not listed, IoU 0.94 is, a D18 fallback always is, a photo with no crop
before is listed as new, and a photo in the exclusion list never is. The items file is what coffeecv.review_masks
reads, its masks the segmenter's full-frame ones, checked against the recorded mask_sha256.

    python -m unittest tests.test_ml43_review_items
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from coffeecv.config import REPO_ROOT
from coffeecv.segment_beans import mask_sha256

_spec = importlib.util.spec_from_file_location("ml43_review_items", REPO_ROOT / "analysis" / "ml43" / "review_items.py")
ri = importlib.util.module_from_spec(_spec)
sys.modules["ml43_review_items"] = ri
_spec.loader.exec_module(ri)

CLS = "class_001__Kenya"


def png(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format="PNG")
    return buf.getvalue()


def entry(file: str, box: list[int] | None, sha: str, area: float = 0.3) -> dict:
    return {"file": file, "canonical": f"data/canonical/s1/{CLS}/{file}.jxl", "fallback": box is None, "box": box,
            "mask_sha256": sha, "mask_area_frac": area}


class Session:
    """One session's crops: {file: (report entry, crop-aligned mask or None on a fallback)}."""

    def __init__(self):
        self.photos: dict[str, tuple[dict, np.ndarray | None]] = {}

    def add(self, file: str, box: list[int] | None, mask: np.ndarray | None, sha: str | None = None):
        self.photos[file] = (entry(file, box, sha or f"sha {file} {box}"), mask)

    def files(self) -> dict[str, bytes]:
        out = {f"{CLS}/segcrop_report.json": json.dumps([e for e, _ in self.photos.values()]).encode()}
        for file, (_, m) in self.photos.items():
            if m is not None:
                out[f"{CLS}/{Path(file).stem}__beanmask.png"] = png(m)
        return out


def ones(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), bool)


class ReviewItems(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        before, after = Session(), Session()
        # same: the box moved by one pixel, the mask in the frame is the same pixels (IoU 1.0)
        before.add("same.jpg", [5, 5, 10, 10], ones(10, 10))
        padded = np.zeros((12, 12), bool)
        padded[1:11, 1:11] = True
        after.add("same.jpg", [4, 4, 12, 12], padded)
        # shrunk: 94 of the 100 pixels kept (IoU 0.94)
        before.add("shrunk.jpg", [0, 0, 10, 10], ones(10, 10))
        shrunk = ones(10, 10)
        shrunk[0, :6] = False
        after.add("shrunk.jpg", [0, 0, 10, 10], shrunk, sha="shrunk today")
        # unchanged by sha: the same full-frame mask, never read
        before.add("sha.jpg", [0, 0, 4, 4], ones(4, 4), sha="S")
        after.add("sha.jpg", [0, 0, 4, 4], ones(4, 4), sha="S")
        # a fallback today, its mask before the same as ever
        before.add("fell.jpg", [0, 0, 4, 4], ones(4, 4), sha="F")
        after.add("fell.jpg", None, None, sha="F2")
        # a fallback before, cropped today
        before.add("rose.jpg", None, None)
        after.add("rose.jpg", [0, 0, 4, 4], ones(4, 4))
        # new since before
        after.add("new.jpg", [0, 0, 4, 4], ones(4, 4))
        # excluded: changed a lot, a fallback even, but declined already
        before.add("gone.jpg", [0, 0, 4, 4], ones(4, 4))
        after.add("gone.jpg", None, None)

        self.cache = self.tmp / "cache"
        listing = [{"md5": self.put(b), "relpath": rel} for rel, b in sorted(before.files().items())]
        dir_md5 = self.put(json.dumps(listing).encode(), ".dir")
        self.lock = {"stages": {"segcrop@s1": {"outs": [{"path": "data/segcropped/s1", "md5": dir_md5}]}}}
        self.segcropped = self.tmp / "segcropped"
        for rel, b in after.files().items():
            (self.segcropped / "s1" / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.segcropped / "s1" / rel).write_bytes(b)
        self.excluded = {("s1", CLS, "gone.jpg")}
        self.items = {it["file"]: it for it in ri.select(self.segcropped, self.lock, self.cache, self.excluded)}

    def put(self, data: bytes, suffix: str = "") -> str:
        md5 = hashlib.md5(data).hexdigest() + suffix
        (self.cache / md5[:2]).mkdir(parents=True, exist_ok=True)
        (self.cache / md5[:2] / md5[2:]).write_bytes(data)
        return md5

    def test_the_photos_listed(self):
        self.assertEqual(set(self.items), {"shrunk.jpg", "fell.jpg", "rose.jpg", "new.jpg"})

    def test_iou_one_is_not_listed_and_094_is(self):
        self.assertNotIn("same.jpg", self.items)
        self.assertEqual(self.items["shrunk.jpg"]["why"], "iou below 0.95")
        self.assertAlmostEqual(self.items["shrunk.jpg"]["iou"], 0.94, places=12)

    def test_a_fallback_is_always_listed(self):
        self.assertEqual(self.items["fell.jpg"]["why"], "fallback")
        self.assertIsNone(self.items["fell.jpg"]["iou"])
        self.assertEqual(self.items["rose.jpg"]["why"], "fallback before")

    def test_a_photo_with_no_crop_before_is_new(self):
        self.assertEqual(self.items["new.jpg"]["why"], "new")
        self.assertIsNone(self.items["new.jpg"]["iou"])

    def test_an_excluded_photo_never_is(self):
        self.assertNotIn("gone.jpg", self.items)

    def test_the_items_file_review_masks_reads(self):
        out = self.tmp / "review"
        made = {}

        def full_mask(item: dict) -> np.ndarray:
            m = np.zeros((20, 20), bool)
            m[:5, :5] = True
            made[item["file"]] = m
            return m

        picked = list(self.items.values())
        for it in picked:
            it["mask_sha256"] = mask_sha256(full_mask(it))
        ri.write_items(picked, out, full_mask)
        with open(out / "items.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertTrue({"item", "path", "mask", "mask_sha256", "why", "iou"} <= set(r))
            self.assertTrue(r["path"].startswith(f"dataset/s1/{CLS}/"))
            saved = np.array(Image.open(r["mask"] if Path(r["mask"]).is_absolute() else REPO_ROOT / r["mask"])) > 0
            self.assertEqual(mask_sha256(saved), r["mask_sha256"])
        shrunk = next(r for r in rows if r["path"].endswith("shrunk.jpg"))
        self.assertEqual(shrunk["iou"], "0.9400")

    def test_a_mask_not_the_recorded_one_is_refused(self):
        picked = list(self.items.values())
        with self.assertRaisesRegex(SystemExit, "not the one segcrop recorded"):
            ri.write_items(picked, self.tmp / "review", lambda it: np.zeros((3, 3), bool))


if __name__ == "__main__":
    unittest.main()
