"""scripts/find_false_positives.py (ticket ML-44 P1, D4-D6, D8, D19): the kind of false positive from the live site's
answer, the batch's queue and its resume, the skip of a file the site refuses and the errors file. The models are
stood in for by a fake answer; the photo reading is the real front path on small fixtures made here. Fast tier.

    python -m unittest discover -s tests -p 'test_find_false_positives.py'
"""
from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import find_false_positives as ffp  # noqa: E402


class Kind(unittest.TestCase):
    """D4: a candidate when the live site keeps the segmenter's mask (it is not under 1.745%, no seg_fallback) or the
    OOD guard lets the photo past (any verdict but a refusal; plan finding 2)."""

    def test_mask_kept_and_guard_refuses_is_segmenter(self):
        self.assertEqual(ffp.candidate_kind(False, "REFUSED (out of distribution)"), "segmenter")

    def test_fallback_and_guard_passes_is_guard(self):
        self.assertEqual(ffp.candidate_kind(True, "predicted"), "guard")
        self.assertEqual(ffp.candidate_kind(True, "NO ANSWER (withheld class)"), "guard")

    def test_mask_kept_and_guard_passes_is_both(self):
        self.assertEqual(ffp.candidate_kind(False, "predicted"), "both")

    def test_fallback_and_refused_is_none(self):
        self.assertEqual(ffp.candidate_kind(True, "REFUSED (out of distribution)"), "none")
        self.assertEqual(ffp.candidate_kind(True, "REFUSED (unmeasurable)"), "none")


class RecordedArea(unittest.TestCase):
    """P1's "the mask's area as the live site counts it": the live site's mask_area_frac, which seg_fallback is decided
    by, is the predicted mask's area at any pixel, the area results.csv records, on a fallback or not."""

    def test_the_recorded_area_is_the_one_the_live_site_compares(self):
        from coffeecv.segment_beans import MASK_SELECT, SegParams, mask_and_crop
        p = SegParams(mask_select=MASK_SELECT[0], min_area_frac=0.01745)
        for rows, fallback in ((20, False), (1, True), (0, True)):
            with self.subTest(rows=rows):
                mask = np.zeros((48, 64), bool)
                mask[:rows, : 64 if rows != 1 else 40] = True
                live = mask_and_crop(np.zeros((48, 64, 3), np.uint8), mask, p).info
                self.assertEqual(live["mask_area_frac"], mask.mean())
                self.assertEqual(live["fallback"], fallback)


def image_bytes(fmt: str, size=(64, 48), colour=(120, 90, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, fmt)
    return buf.getvalue()


class Skip(unittest.TestCase):
    """D19: a file the live site refuses before it reads it (not an accepted format, ADR 0034) is skipped, with why."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_a_tiff_is_skipped(self):
        (self.dir / "scan.tif").write_bytes(image_bytes("TIFF"))
        self.assertIn("not an accepted format", ffp.site_refuses(self.dir / "scan.tif"))

    def test_a_text_file_is_skipped(self):
        (self.dir / "notes.txt").write_text("no photo here")
        self.assertIn("not an accepted format", ffp.site_refuses(self.dir / "notes.txt"))

    def test_a_jpeg_and_a_png_are_read(self):
        (self.dir / "a.jpg").write_bytes(image_bytes("JPEG"))
        (self.dir / "b.png").write_bytes(image_bytes("PNG"))
        self.assertIsNone(ffp.site_refuses(self.dir / "a.jpg"))
        self.assertIsNone(ffp.site_refuses(self.dir / "b.png"))


def rotated_jpeg(size=(64, 48)) -> bytes:
    """A JPEG stored 64 wide, 48 high, whose EXIF orientation 6 turns it 90 degrees: upright it is 48 x 64."""
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


class FrontPicture(unittest.TestCase):
    """D5: the photo the models read is the front's canonical photo (FRONT_SETTINGS), read back to 8-bit sRGB, as the
    live site reads it (ADR 0033, 0036), not the original decoded as it is stored."""

    def test_the_picture_is_upright_rgb(self):
        picture = ffp.front_picture(rotated_jpeg(), "turned.jpg")
        self.assertEqual(picture.shape, (64, 48, 3))
        self.assertEqual(picture.dtype, np.uint8)
        self.assertGreater(int(picture[..., 0].mean()), int(picture[..., 1].mean()) + 100)   # still red

    def test_a_broken_jpeg_is_unreadable(self):
        with self.assertRaises(ffp.canonical.Unreadable):
            ffp.front_picture(image_bytes("JPEG")[:200], "cut.jpg")


def answer(picture: np.ndarray, mask_rows: int, seg_fallback: bool, verdict: str) -> ffp.Answer:
    """A stand-in for the live models' answer: the top `mask_rows` rows masked."""
    mask = np.zeros(picture.shape[:2], bool)
    mask[:mask_rows] = True
    box = None if seg_fallback else [0, 0, picture.shape[1], mask_rows]
    return ffp.Answer(picture, mask, seg_fallback, box, verdict, 0.25 if verdict == "predicted" else 0.9)


class FakeLivePath:
    """What the scan asks of the models, by file stem: mask rows, seg_fallback, verdict; "broken" raises as an
    unreadable photo does. Counts its calls, so a resume can be shown to read each photo once."""
    PLAN = {"masked": (20, False, "REFUSED (out of distribution)"), "accepted": (0, True, "predicted"),
            "both": (30, False, "NO ANSWER (withheld class)"), "plain": (1, True, "REFUSED (out of distribution)")}

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, data: bytes, name: str) -> ffp.Answer:
        self.calls.append(name)
        stem = Path(name).stem
        if stem.startswith("broken"):
            raise ffp.canonical.Unreadable("not a photo it can read")
        rows, fallback, verdict = self.PLAN[stem]
        return answer(np.full((48, 64, 3), 128, np.uint8), rows, fallback, verdict)


class Scan(unittest.TestCase):
    """The batch: one row per photo in results.csv, a candidate's photo and overlay copied to review/ (the original
    left where it was, plan finding 3), a skipped file and an unreadable one listed with why, and a run that resumes
    where it stopped. A batch folder belongs to one photos folder, so a new batch never walks an old queue."""

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.photos, self.batch = root / "photos", root / "batch"
        (self.photos / "trip").mkdir(parents=True)
        for name in ("masked.jpg", "accepted.jpg", "trip/both.jpg", "plain.jpg"):
            (self.photos / name).write_bytes(image_bytes("JPEG"))
        (self.photos / "scan.tif").write_bytes(image_bytes("TIFF"))
        (self.photos / "broken.jpg").write_bytes(image_bytes("JPEG")[:200])
        self.live = FakeLivePath()

    def results(self) -> dict[str, dict]:
        with open(self.batch / "results.csv", newline="") as f:
            return {r["photo"]: r for r in csv.DictReader(f)}

    def test_each_photo_gets_its_kind_and_the_live_numbers(self):
        counts = ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        rows = self.results()
        self.assertEqual({p: r["kind"] for p, r in rows.items()},
                         {"masked.jpg": "segmenter", "accepted.jpg": "guard", "trip/both.jpg": "both",
                          "plain.jpg": "none"})
        self.assertEqual(rows["masked.jpg"]["mask_area_any"], "0.416667")   # 20 of 48 rows
        self.assertEqual(rows["plain.jpg"]["mask_area_any"], "0.020833")    # 1 of 48: under the live threshold
        self.assertEqual(rows["plain.jpg"]["seg_fallback"], "1")
        self.assertEqual(rows["accepted.jpg"]["verdict"], "predicted")
        self.assertEqual(rows["accepted.jpg"]["probe"], "0.2500")
        self.assertEqual(counts, {"segmenter": 1, "guard": 1, "both": 1, "none": 1, "skipped": 1, "errors": 1})

    def test_candidates_are_copied_with_an_overlay_and_originals_stay(self):
        ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        review = sorted(p.name for p in (self.batch / "review").iterdir())
        self.assertEqual(review, ["accepted.jpg", "accepted.jpg.overlay.jpg", "masked.jpg", "masked.jpg.overlay.jpg",
                                  "trip__both.jpg", "trip__both.jpg.overlay.jpg"])
        self.assertTrue((self.photos / "masked.jpg").exists())
        self.assertEqual((self.batch / "review" / "masked.jpg").read_bytes(), (self.photos / "masked.jpg").read_bytes())
        with Image.open(self.batch / "review" / "masked.jpg.overlay.jpg") as im:
            overlay = np.asarray(im.convert("RGB")).astype(int)
        self.assertGreater(overlay[30, 32, 0] - overlay[30, 32, 1], -10)    # unmasked: grey
        self.assertGreater(overlay[10, 32, 0] - overlay[10, 32, 1], 80)     # masked: tinted red

    def test_the_tiff_is_skipped_and_the_broken_photo_is_an_error(self):
        ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        self.assertNotIn("scan.tif", self.live.calls)
        self.assertIn("scan.tif\tnot an accepted format", (self.batch / "skipped.txt").read_text())
        self.assertIn("broken.jpg\tUnreadable: not a photo it can read", (self.batch / "errors.txt").read_text())
        self.assertNotIn("broken.jpg", self.results())

    def test_a_stopped_run_resumes_and_reads_each_photo_once(self):
        seen = []
        ffp.scan(self.photos, self.batch, self.live, stop=lambda: len(seen) >= 2, log=seen.append)
        self.assertLess(len(self.live.calls), 5)
        ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        self.assertEqual(sorted(self.live.calls), ["accepted.jpg", "both.jpg", "broken.jpg", "masked.jpg",
                                                   "plain.jpg"])
        self.assertEqual(len(self.results()), 4)

    def test_a_batch_folder_is_for_one_photos_folder(self):
        ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        other = self.photos.parent / "other"
        other.mkdir()
        with self.assertRaises(ValueError):
            ffp.scan(other, self.batch, self.live, log=lambda s: None)

    def test_ten_errors_in_a_row_stop_the_run(self):
        for i in range(12):
            (self.photos / f"broken{i:02}.jpg").write_bytes(image_bytes("JPEG")[:200])
        for name in ("masked.jpg", "accepted.jpg", "trip/both.jpg", "plain.jpg"):
            (self.photos / name).unlink()
        with self.assertRaises(ffp.TooManyErrors):
            ffp.scan(self.photos, self.batch, self.live, log=lambda s: None)
        self.assertEqual(len(self.live.calls), ffp.MAX_ERRORS_IN_A_ROW)

    def test_a_stop_for_ten_errors_in_a_row_leaves_them_retryable(self):
        """Ten in a row is a broken setup, not ten broken photos: a resume once it is fixed reads them again. An error
        the run moved past stays listed, and is not retried."""
        (self.photos / "broken.jpg").unlink()
        for name in ("masked.jpg", "accepted.jpg", "trip/both.jpg", "plain.jpg"):
            (self.photos / name).unlink()
        (self.photos / "broken_alone.jpg").write_bytes(image_bytes("JPEG"))
        for i in range(ffp.MAX_ERRORS_IN_A_ROW):
            (self.photos / f"down{i:02}.jpg").write_bytes(image_bytes("JPEG"))
        queue = ["broken_alone.jpg", "plain.jpg"] + [f"down{i:02}.jpg" for i in range(ffp.MAX_ERRORS_IN_A_ROW)]
        (self.photos / "plain.jpg").write_bytes(image_bytes("JPEG"))
        self.batch.mkdir()
        (self.batch / "queue.txt").write_text("".join(q + "\n" for q in queue))
        (self.batch / "source.txt").write_text(str(self.photos.resolve()) + "\n")

        def setup_down(data, name):
            if name.startswith("down"):
                raise RuntimeError("the model host is gone")
            return self.live(data, name)

        with self.assertRaises(ffp.TooManyErrors):
            ffp.scan(self.photos, self.batch, setup_down, log=lambda s: None)
        self.assertEqual((self.batch / "errors.txt").read_text(),
                         "broken_alone.jpg\tUnreadable: not a photo it can read\n")
        retried = []

        def fixed(data, name):
            retried.append(name)
            return answer(np.full((48, 64, 3), 128, np.uint8), 1, True, "REFUSED (out of distribution)")

        counts = ffp.scan(self.photos, self.batch, fixed, log=lambda s: None)
        self.assertEqual(sorted(retried), [f"down{i:02}.jpg" for i in range(ffp.MAX_ERRORS_IN_A_ROW)])
        self.assertEqual(counts["errors"], 1)


class Served(unittest.TestCase):
    """D5: the scan runs the model /analyze serves, with its patch count, read from webapp/app.py, not copied."""

    def test_the_served_checkpoint_and_patch_count(self):
        checkpoint, n_patches = ffp.served()
        self.assertEqual(checkpoint, REPO / "models" / "dino3b16_segxl0v8_s123.pt")   # ML-43's live model
        self.assertEqual(n_patches, 40)


if __name__ == "__main__":
    unittest.main()
