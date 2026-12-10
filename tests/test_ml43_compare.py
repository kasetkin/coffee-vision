"""ML-43 P1: analysis/ml43/compare.py, the paired comparison of two sides, with no bar and no verdict.

On made runs in a made experiments/ and a made scratch pool (never the real record): a side against itself gives
zero deltas, a zero interval and no changed answers; a planted change of one photo is listed; runs whose
metrics.json class_ids differ are refused; each class's photos per split are counted, and Nicaragua's photos are
listed per split with finding 2's JPEG/DNG twins marked; macro-F1 without Nicaragua is reported per side, beside
--prior runs that never had it.

    python -m unittest tests.test_ml43_compare
"""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sklearn.metrics import f1_score

from coffeecv import compare_experiments
from coffeecv.class_list import load_classes
from coffeecv.config import REPO_ROOT
from coffeecv.dataset import CapturePhoto, split_photos_by_class

_spec = importlib.util.spec_from_file_location("ml43_compare", REPO_ROOT / "analysis" / "ml43" / "compare.py")
cmp43 = importlib.util.module_from_spec(_spec)
sys.modules["ml43_compare"] = cmp43
_spec.loader.exec_module(cmp43)

CLASSES = ["Kenya", "Nicaragua"]
FRAC = {"train": 0.7, "val": 0.15, "test": 0.15}
TWINS = ("20261123_103229_Pixel_9_Pro_Nicaragua__cropped.jxl", "20261123_103231_Pixel_9_Pro_Nicaragua__cropped.jxl")
NICARAGUA = [*TWINS, "20261123_103130_Pixel_9_Pro_Nicaragua__cropped.jxl",
             "20261123_103202_Pixel_9_Pro_Nicaragua__cropped.jxl", "20261123_103315_Pixel_9_Pro_Nicaragua__cropped.jxl",
             "20261123_103322_Pixel_9_Pro_Nicaragua__cropped.jxl", "20261206_200159_SM-S921B_Nicaragua_Ilia__cropped.jxl"]
KENYA = [f"k{i:02d}__cropped.jxl" for i in range(14)]
N_BOOT = 200


class Made:
    """A made scratch pool and made runs over it: two patches per val/test photo, every one right unless planted."""

    def __init__(self, root: Path):
        self.root = root
        self.exp = root / "experiments"
        self.exp.mkdir()
        classes = load_classes(REPO_ROOT / "dataset" / "classes.txt")
        self.folder = {c: classes.folders[c][0] for c in CLASSES}
        self.pool = root / "scratch" / "pool"
        self.photos = {"Kenya": KENYA, "Nicaragua": NICARAGUA}
        for c, names in self.photos.items():
            d = self.pool / f"class_{self.folder[c]}__{c}"
            d.mkdir(parents=True)
            for n in names:
                (d / n).write_bytes(b"crop")
        self.pool_rel = str(self.pool.relative_to(REPO_ROOT))

    def split(self, seed: int, cls: str) -> dict[str, list[str]]:
        photos = [CapturePhoto("pool", n, self.pool / n, self.folder[cls]) for n in self.photos[cls]]
        return {s: [p.name for p in ps] for s, ps in split_photos_by_class(photos, seed, CLASSES.index(cls),
                                                                           FRAC).items()}

    def run(self, exp: int, seed: int, class_ids=CLASSES, wrong: dict[str, str] | None = None) -> None:
        """exp<exp> at `seed`; `wrong` {photo: predicted class} turns that photo's patches to another class."""
        wrong = wrong or {}
        d = self.exp / f"exp{exp}__made_s{seed}"
        d.mkdir()
        metrics = {"class_ids": list(class_ids), "splits": {}}
        for split in ("val", "test"):
            rows = []
            for cls in [c for c in CLASSES if c in class_ids]:
                for photo in self.split(seed, cls)[split]:
                    pred = wrong.get(photo, cls)
                    for _ in range(2):
                        rows.append({"true_label": cls, "pred_label": pred, "capture": "pool", "photo": photo,
                                     "folder_id": self.folder[cls],
                                     **{f"p_{c}": 0.9 if c == pred else 0.1 / max(1, len(class_ids) - 1)
                                        for c in class_ids}})
            with open(d / f"predictions_{split}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            y = [r["true_label"] for r in rows]
            p = [r["pred_label"] for r in rows]
            f1 = f1_score(y, p, labels=list(class_ids), average=None, zero_division=0)
            metrics["splits"][split] = {"macro_f1": float(f1.mean()),
                                        "per_class": {c: {"f1": float(v), "label": c} for c, v in zip(class_ids, f1)}}
        (d / "metrics.json").write_text(json.dumps(metrics))
        (d / "config.json").write_text(json.dumps({
            "seed": seed, "train_capture_dirs": [self.pool_rel], "classes_file": "dataset/classes.txt",
            "train_photo_frac": FRAC["train"], "val_photo_frac": FRAC["val"], "test_photo_frac": FRAC["test"],
            "env": {"git_commit": "made"}}))
        (d / "meta.json").write_text(json.dumps({"note": f"made run {exp}"}))


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp(dir=REPO_ROOT))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.made = Made(tmp)
        for e, s in ((1, 42), (2, 123)):
            self.made.run(e, s)
        for p in (mock.patch.object(cmp43.p7, "EXP", self.made.exp),
                  mock.patch.object(compare_experiments, "EXPERIMENTS_DIR", self.made.exp)):
            p.start()
            self.addCleanup(p.stop)

    def compare(self, base, new, prior=None) -> str:
        return cmp43.run(base, new, "t", n_boot=N_BOOT, rng_seed=1, prior=prior)

    def test_a_side_against_itself_is_zero(self):
        text = self.compare([1, 2], [1, 2])
        self.assertIn("test Δ: mean +0.0000, range +0.0000 .. +0.0000", text)
        self.assertIn("mean +0.0000; bootstrap SE 0.0000; 95% interval [+0.0000, +0.0000]", text)
        self.assertIn("no photo answer changed", text)
        self.assertIn("patch predictions changed 0/", text)
        self.assertNotIn("MET", text)
        self.assertNotIn("MISSED", text)

    def test_a_changed_answer_is_listed(self):
        photo = self.made.split(42, "Kenya")["test"][0]
        self.made.run(3, 42, wrong={photo: "Nicaragua"})
        self.made.run(4, 123)
        text = self.compare([1, 2], [3, 4])
        self.assertIn(f"seed  42 test: {photo} (Kenya): Kenya -> Nicaragua, right -> wrong", text)
        self.assertNotIn("seed  42 test: no photo answer changed", text)
        self.assertIn("seed 123 test: no photo answer changed", text)

    def test_runs_whose_class_ids_differ_are_refused(self):
        self.made.run(3, 42, class_ids=["Nicaragua", "Kenya"])
        self.made.run(4, 123)
        with self.assertRaisesRegex(SystemExit, "class_ids"):
            self.compare([1, 2], [3, 4])

    def test_photos_per_split_and_nicaragua_listed_with_its_twins(self):
        text = self.compare([1, 2], [1, 2])
        n_val = max(1, round(0.15 * 7))
        self.assertRegex(text, rf"Nicaragua\s+7\s+{7 - 2 * n_val}\s+{n_val}\s+{n_val}")
        self.assertRegex(text, r"Kenya\s+14\s+10\s+2\s+2")
        section = text.split("Nicaragua's photos per split")[1]
        for seed in (42, 123):
            sp = self.made.split(seed, "Nicaragua")
            block = section.split(f"seed {seed:>3}:")[1].split("seed ")[0]
            for split, names in sp.items():
                line = next(ln for ln in block.splitlines() if ln.strip().startswith(f"{split}:"))
                for n in names:
                    self.assertIn(n.removesuffix("__cropped.jxl"), line)
        self.assertEqual(section.count("[twin of 20261123_103231]"), 2)
        self.assertEqual(section.count("[twin of 20261123_103229]"), 2)

    def test_without_nicaragua_drops_its_patches_and_counts_answers_of_it(self):
        lost = self.made.split(42, "Nicaragua")["test"][0]
        called = self.made.split(42, "Kenya")["val"][0]
        self.made.run(3, 42, wrong={lost: "Kenya", called: "Nicaragua"})
        self.made.run(4, 123)
        section = self.compare([1, 2], [3, 4]).split("7. Without Nicaragua")[1]
        # Nicaragua's photo answered Kenya: its patches are dropped, so Kenya's test F1 is whole again
        self.assertRegex(section, r"seed  42\s+val 1\.0000\s+test 1\.0000\s+\|\s+val 0\.\d+\s+test 1\.0000")
        self.assertIn("seed  42: 2 val and 0 test patches of other classes answered Nicaragua", section)
        self.assertIn("test Δ mean +0.0000", section)

    def test_prior_runs_without_nicaragua_are_shown_unpaired(self):
        self.made.run(5, 42, class_ids=["Kenya"])
        self.made.run(6, 123, class_ids=["Kenya"])
        section = self.compare([1, 2], [1, 2], prior=[5, 6]).split("7. Without Nicaragua")[1]
        self.assertRegex(section, r"exp5 \(seed 42\): val 1\.0000, test 1\.0000")
        self.assertIn("not paired", section)

    def test_a_prior_run_with_nicaragua_or_other_classes_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "prior"):
            self.compare([1, 2], [1, 2], prior=[1, 2])


if __name__ == "__main__":
    unittest.main()
