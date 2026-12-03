"""webapp/deploy/model_picture.py (ticket OPS-27, plan P1): the front's and the host's model picture of one JPEG XL
compared by tile hashes, the differing tiles fetched and their largest difference held to 1 level (D5, D7). Plain
unittest.

    python -m unittest tests.test_model_picture -v

The comparison runs on pictures made here (numpy arrays standing for a host's read-back); the script itself runs once
on a JPEG XL canonicalized here, through its own output format, and once on a coffeecv stub without coffeecv.readback,
a release from before ML-37 (D6).
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "webapp" / "deploy" / "model_picture.py"
sys.path.insert(0, str(SCRIPT.parent))
import model_picture as mp  # noqa: E402

from tests._tiers import real_data  # noqa: E402


def picture(h: int = 40, w: int = 52, seed: int = 0) -> np.ndarray:
    """A model picture, H x W x 3 uint8; 40 x 52 cuts the edge tiles of a 16 px grid short on both sides."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


class Comparison(unittest.TestCase):
    def test_a_picture_against_itself_passes_at_0_with_no_second_round(self):
        a = mp.describe(picture())
        b = mp.describe(picture())
        self.assertEqual(mp.differing_tiles(a, b), [])
        result = mp.compare(a, b)
        self.assertEqual((result.largest, result.samples, result.failures), (0, 0, []))

    def _off_by(self, step: int) -> mp.Verdict:
        """The front's picture and the host's with one sample of the bottom-right edge tile (8 x 4 px) off by `step`,
        through both rounds."""
        front, host = picture(), picture()
        v = int(host[38, 50, 1])
        host[38, 50, 1] = v + step if v + step <= 255 else v - step
        a, b = mp.describe(front), mp.describe(host)
        ids = mp.differing_tiles(a, b)
        self.assertEqual(ids, [2 * 4 + 3])   # a 3 x 4 grid of 16 px tiles, row-major
        return mp.compare(a, b, mp.tiles(front, ids), mp.tiles(host, ids))

    def test_one_sample_off_by_1_in_an_edge_tile_passes(self):
        result = self._off_by(1)
        self.assertEqual((result.largest, result.samples, result.failures), (1, 1, []))

    def test_one_sample_off_by_2_in_an_edge_tile_fails(self):
        result = self._off_by(2)
        self.assertEqual((result.largest, result.samples), (2, 1))
        self.assertEqual(len(result.failures), 1)
        self.assertIn("2 levels", result.failures[0])

    def test_a_size_mismatch_fails_with_no_second_round(self):
        a, b = mp.describe(picture(40, 52)), mp.describe(picture(40, 51))
        with self.assertRaisesRegex(mp.Mismatch, "52 x 40.*51 x 40"):
            mp.differing_tiles(a, b)
        result = mp.compare(a, b)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("51 x 40", result.failures[0])

    def test_more_differing_tiles_than_the_limit_fail_unfetched(self):
        """Every one of the 12 tiles of 40 x 52 differs: over a limit of 11, a failure with the count; at 12, fetched."""
        front, host = picture(), picture() ^ 1
        a, b = mp.describe(front), mp.describe(host)
        result = mp.compare(a, b, max_tiles=11)
        self.assertEqual(result.failures, ["too many differing tiles: 12, over the 11 fetched at most (MAX_TILES)"])
        ids = mp.differing_tiles(a, b, max_tiles=12)
        self.assertEqual(len(ids), 12)
        result = mp.compare(a, b, mp.tiles(front, ids), mp.tiles(host, ids), max_tiles=12)
        self.assertEqual((result.largest, result.samples, result.failures), (1, 40 * 52 * 3, []))

    def test_one_release_without_the_read_back_is_a_check_that_cannot_run(self):
        skip = {"skip": "no coffeecv.readback"}
        self.assertIsNotNone(mp.compare(skip, skip).skipped)
        result = mp.compare(mp.describe(picture()), skip)
        self.assertIsNone(result.skipped)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("host", result.failures[0])


def run(*args: str, pythonpath: Path = REPO) -> subprocess.CompletedProcess:
    """The script as the deploy runs it on a host: its own file, the release's root on PYTHONPATH (D6)."""
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(pythonpath)})


class Script(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def release(self, canonical_py: str) -> Path:
        """A release's coffeecv without ML-37's read-back (no coffeecv/readback.py), its canonical.py as given."""
        release = self.tmp / "release"
        (release / "coffeecv").mkdir(parents=True)
        (release / "coffeecv" / "__init__.py").write_text("")
        (release / "coffeecv" / "canonical.py").write_text(canonical_py)
        return release

    def test_a_release_without_the_read_back_is_skipped_with_a_note(self):
        """Before ML-37 a release has load_canonical (since ML-19) but no coffeecv.readback: skipped, its
        load_canonical not called (D6)."""
        release = self.release("def load_canonical(data):\n    raise RuntimeError('called')\n")
        photo = self.tmp / "smoke.jxl"
        photo.write_bytes(b"not read")
        r = run("describe", str(photo), pythonpath=release)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("no coffeecv.readback", mp.decode_line(r.stdout, "PICTURE")["skip"])
        for desc in ("front", "host"):
            (self.tmp / f"{desc}.desc").write_text(r.stdout)
        r = run("compare", str(self.tmp / "front.desc"), str(self.tmp / "host.desc"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("skipped", r.stdout)

    def test_a_release_without_the_read_back_whose_canonical_cannot_be_imported_is_skipped(self):
        release = self.release("import a_module_this_host_lacks\n")
        photo = self.tmp / "smoke.jxl"
        photo.write_bytes(b"not read")
        r = run("describe", str(photo), pythonpath=release)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("no coffeecv.readback", mp.decode_line(r.stdout, "PICTURE")["skip"])

    @real_data   # no real photo, but five runs of the script, ~2 s
    def test_a_description_and_its_tiles_round_trip_through_the_scripts_output(self):
        """The front's side through the script on a JPEG XL made here; the host's, the same picture with one sample
        off by 1, through the same format: differing names its tile, tiles fetches it, compare passes at 1."""
        from coffeecv import canonical

        buf = io.BytesIO()
        Image.fromarray(picture(40, 52)).save(buf, "PNG")
        photo = self.tmp / "smoke.jxl"
        photo.write_bytes(canonical.canonicalize_with(buf.getvalue(), "smoke.png", canonical.FRONT_SETTINGS).canonical)
        r = run("describe", str(photo))
        self.assertEqual(r.returncode, 0, r.stderr)
        front = mp.decode_line(r.stdout, "PICTURE")
        self.assertEqual((front["width"], front["height"], len(front["tiles"])), (52, 40, 12 * 8))
        self.assertGreater(front["peak_mb"], 0)
        (self.tmp / "front.picture").write_text(r.stdout)

        r = run("compare", str(self.tmp / "front.picture"), str(self.tmp / "front.picture"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("largest difference 0, 0 samples differ in 0 of 12 tiles", r.stdout)

        host = canonical.load_canonical(photo.read_bytes()).copy()
        host[5, 20, 0] = host[5, 20, 0] + 1 if host[5, 20, 0] < 255 else 254
        (self.tmp / "host.picture").write_text(mp.encode_line("PICTURE", {**mp.describe(host), "peak_mb": 1}) + "\n")
        r = run("differing", str(self.tmp / "front.picture"), str(self.tmp / "host.picture"))
        self.assertEqual((r.returncode, r.stdout), (0, "1\n"), r.stderr)
        (self.tmp / "ids").write_text(r.stdout)

        r = run("tiles", str(photo), str(self.tmp / "ids"))
        self.assertEqual(r.returncode, 0, r.stderr)
        (self.tmp / "front.tiles").write_text(r.stdout)
        (self.tmp / "host.tiles").write_text(mp.encode_line("TILES", mp.tiles(host, [1])) + "\n")
        r = run("compare", str(self.tmp / "front.picture"), str(self.tmp / "host.picture"),
                "--tiles", str(self.tmp / "front.tiles"), str(self.tmp / "host.tiles"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("largest difference 1, 1 samples differ in 1 of 12 tiles", r.stdout)

        r = run("compare", str(self.tmp / "front.picture"), str(self.tmp / "host.picture"))
        self.assertEqual(r.returncode, 1, "the hashes differ and no tiles were fetched: the check cannot run")


if __name__ == "__main__":
    unittest.main()
