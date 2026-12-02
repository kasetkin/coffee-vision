"""Tests for analysis/ml40/p1_dump_inputs.py, ML-40's inspection folder (ticket D9, plan P1). Plain unittest.

Run from the repo root:  python -m unittest tests.test_ml40_inspection_folder -v

A dumped file is the model input to within 16 bits' rounding, 1/131,070, and tagged as what it is: lossless 16-bit
sRGB. The real-data tests read the photos and pass17's labels under tests._tiers.DATA_ROOT.
"""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import imagecodecs
import numpy as np

from coffeecv import model_io
from coffeecv.canonical_store import load_for_record
from coffeecv.config import REPO_ROOT
from coffeecv.jxl_header import read_header

from tests._tiers import DATA_ROOT, real_data

BOUND = 1 / 131070


def _script():
    """The script as a module; on sys.path by its folder, so its process pool's spawned workers import it too."""
    folder = str(REPO_ROOT / "analysis" / "ml40")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module("p1_dump_inputs")


def _decoded(path: Path) -> np.ndarray:
    return imagecodecs.jpegxl_decode(path.read_bytes()).astype(np.float64) / 65535


class TestEncodeFrame(unittest.TestCase):
    def test_decodes_to_the_frame_within_half_a_16_bit_step(self):
        rng = np.random.default_rng(0)
        frame = rng.random((64, 48, 3)).astype(np.float32)
        frame[:3, :3] = (0.0, 1.0, 0.5)
        back = imagecodecs.jpegxl_decode(_script().encode_frame(frame)).astype(np.float64) / 65535
        self.assertEqual(back.shape, frame.shape)
        self.assertLessEqual(float(np.abs(back - frame).max()), BOUND)

    def test_tagged_lossless_16_bit_srgb(self):
        h = read_header(_script().encode_frame(np.zeros((16, 16, 3), np.float32)))
        self.assertEqual((h.bits_per_sample, h.float_sample, h.xyb_encoded), (16, False, False))
        self.assertEqual((h.colour.primaries, h.colour.transfer, h.colour.white_point), ("sRGB", "sRGB", "D65"))

    def test_refuses_what_is_not_a_frame(self):
        with self.assertRaises(ValueError):
            _script().encode_frame(np.full((4, 4, 3), 1.5, np.float32))
        with self.assertRaises(ValueError):
            _script().encode_frame(np.zeros((4, 4, 3), np.uint8))


class TestPadFrame(unittest.TestCase):
    def test_an_augmented_file_is_the_frame_the_fine_tune_feeds_the_encoder(self):
        """A training draw is already at serving's resize (ML-40 P4): the dump only pads it, and that padded frame,
        scaled by SAM's mean and std, is seg_finetune.frame_input's."""
        from coffeecv.seg_finetune import frame_input
        draw = np.random.default_rng(1).random((64, 37, 3)).astype(np.float32)
        padded = _script().pad_frame(draw, 64)
        self.assertEqual(padded.shape, (64, 64, 3))
        np.testing.assert_array_equal(padded[:, 37:], 0)
        x = np.zeros((1, 3, 64, 64), np.float32)
        x[0] = model_io._to_chw_normalised(padded, model_io.SAM_MEAN, model_io.SAM_STD)
        x[0, :, :, 37:] = 0        # sam_input leaves the padding at zero after the scaling
        np.testing.assert_array_equal(x, frame_input(draw, 64))


@real_data
class TestOnRealPhotos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from coffeecv.seg_dataset import load_seg_dataset
        cls.mod = _script()
        cls.ents = [e for e in load_seg_dataset() if (DATA_ROOT / e["path"]).exists()][:2]
        if not cls.ents or not (DATA_ROOT / "data" / "ml5_labels" / "pass17" / "labels.csv").exists():
            raise unittest.SkipTest("dataset photos or pass17 missing -- dvc pull, or set COFFEECV_DATA_ROOT")

    def test_a_dumped_frame_is_serving_s_model_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.mod.dump_frames(self.ents, out, DATA_ROOT, side=1024, jobs=1)
            for e in self.ents:
                f = out / "frame" / e["split"] / (Path(e["path"]).stem + ".jxl")
                frame, _ = model_io.sam_frame(load_for_record(DATA_ROOT / e["path"], e["sha256"]), 1024)
                with self.subTest(photo=e["path"]):
                    self.assertLessEqual(float(np.abs(_decoded(f) - frame).max()), BOUND)

    def test_a_resumed_augmented_dump_equals_an_uninterrupted_one(self):
        rows = self.mod.training_rows("pass17", DATA_ROOT)[:5]
        spec = self.mod.augment_spec()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.mod.dump_augmented(rows, Path(a), side=1024, spec=spec, seed=42, jobs=2)
            self.mod.dump_augmented(rows, Path(b), side=1024, spec=spec, seed=42, jobs=2, stop_after=2)
            self.assertEqual(len(list((Path(b) / "augmented").glob("*.jxl"))), 2)
            self.mod.dump_augmented(rows, Path(b), side=1024, spec=spec, seed=42, jobs=2)
            names = sorted(p.name for p in (Path(a) / "augmented").glob("*.jxl"))
            self.assertEqual(len(names), 5)
            for n in names:
                with self.subTest(file=n):
                    self.assertEqual((Path(a) / "augmented" / n).read_bytes(), (Path(b) / "augmented" / n).read_bytes())


if __name__ == "__main__":
    unittest.main()
