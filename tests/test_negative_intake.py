"""coffeecv.negative_intake (ticket ML-44 P3): D20's names for the intake's negatives, the map from each original's
name to its new one, and part 2's front check (D3). Plain unittest, on photos made here; needs exiftool.

    python -m unittest discover -s tests -p 'test_negative_intake.py'
"""
from __future__ import annotations

import csv
import io
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from coffeecv import negative_intake as ni


def jpeg(model: str | None = None, shot: str | None = None, size=(64, 48)) -> bytes:
    """A small JPEG with EXIF Model and DateTimeOriginal ("YYYY:MM:DD HH:MM:SS") when given."""
    exif = Image.Exif()
    if model is not None:
        exif[0x0110] = model
    if shot is not None:
        exif.get_ifd(0x8769)[0x9003] = shot
    buf = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


class Names(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "photos"
        self.dest = self.tmp / "user_realworld"
        self.src.mkdir()
        self.dest.mkdir()

    def put(self, name: str, data: bytes, mtime: datetime | None = None) -> Path:
        path = self.src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mtime is not None:
            os.utime(path, (mtime.timestamp(), mtime.timestamp()))
        return path

    def names(self, *paths: Path) -> dict[str, str]:
        return {n.original.name: n.new for n in ni.name_photos(list(paths), self.dest)}

    def test_time_and_camera_from_exif(self):
        p = self.put("Maria at the lake 2019.jpg", jpeg("Redmi 4", "2019:07:14 16:02:33"))
        self.assertEqual(self.names(p), {p.name: "20190714_160233_Redmi_4_ood_negative.jpg"})

    def test_without_exif_the_time_from_the_original_name(self):
        a = self.put("IMG_20260505_110109_307.jpg", jpeg())
        b = self.put("Screenshot_2021-03-04-07-08-09.jpg", jpeg())
        self.assertEqual(self.names(a, b), {a.name: "20260505_110109_unknown_ood_negative.jpg",
                                            b.name: "20210304_070809_unknown_ood_negative.jpg"})

    def test_without_exif_or_a_time_in_the_name_the_modification_time(self):
        p = self.put("IMG_2625.JPG", jpeg(), mtime=datetime(2026, 10, 19, 8, 30, 5))
        self.assertEqual(self.names(p), {p.name: "20261019_083005_unknown_ood_negative.JPG"})
        self.assertEqual(ni.name_photos([p], self.dest)[0].time_source, "mtime")

    def test_the_camera_token_as_the_folder_writes_it(self):
        # EXIF Model as the folder's earlier names carry it (2026-11-10): the OnePlus 7 Pro's three spellings apart
        # (D10), spaces as underscores.
        for model, token in [("Pixel 9 Pro", "Pixel_9_Pro"), ("GM1910", "GM1910"), ("OnePlus", "OnePlus"),
                             ("iPhone 17 Pro", "iPhone_17_Pro"), ("Redmi Note 14 Pro", "Redmi_Note_14_Pro"),
                             ("Canon EOS 550D", "Canon_EOS_550D"), ("  ", "unknown"), (None, "unknown")]:
            with self.subTest(model=model):
                self.assertEqual(ni.camera_token(model), token)

    def test_a_clash_with_the_folder_or_the_batch_takes_2_then_3(self):
        (self.dest / "20190714_160233_Redmi_4_ood_negative.jpg").write_bytes(b"earlier")
        a = self.put("a/one.jpg", jpeg("Redmi 4", "2019:07:14 16:02:33"))
        b = self.put("b/two.jpeg", jpeg("Redmi 4", "2019:07:14 16:02:33"))
        # A stem the folder holds under another extension clashes too: a photo's id drops its suffix (ML-28 D5).
        (self.dest / "20200101_000000_unknown_ood_negative.dng").write_bytes(b"raw")
        c = self.put("IMG_20200101_000000.JPG", jpeg())
        self.assertEqual(self.names(a, b, c), {"one.jpg": "20190714_160233-2_Redmi_4_ood_negative.jpg",
                                               "two.jpeg": "20190714_160233-3_Redmi_4_ood_negative.jpeg",
                                               c.name: "20200101_000000-2_unknown_ood_negative.JPG"})

    def test_the_map_from_original_to_new_name(self):
        a = self.put("Maria/at the lake.jpg", jpeg("Redmi 4", "2019:07:14 16:02:33"))
        out = self.tmp / "intake_names.csv"
        ni.write_map(ni.name_photos([a], self.dest), out)
        with out.open(newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [{"original": str(a),
                                                        "new": "20190714_160233_Redmi_4_ood_negative.jpg",
                                                        "time_source": "exif"}])
        with self.assertRaises(FileExistsError):   # a map is never overwritten: it is the only way back (R1)
            ni.write_map([], out)

    def test_the_map_is_never_written_where_git_would_publish_it(self):
        published = ni.REPO_ROOT / "docs" / "ml44_intake_names.csv"
        with self.assertRaises(ValueError):
            ni.write_map([], published)
        self.assertFalse(published.exists())
        self.assertTrue(ni.ignored_by_git(ni.DEFAULT_MAP))


class FrontCheck(unittest.TestCase):
    """D3: a part 2 photo canonicalizes with the front's settings, or the reason it does not; nothing else."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def put(self, name: str, data: bytes) -> Path:
        (path := self.tmp / name).write_bytes(data)
        return path

    def test_a_photo_that_canonicalizes(self):
        self.assertIsNone(ni.front_check(self.put("ok.jpg", jpeg("Pixel 7", "2026:12:01 10:00:00"))))

    def test_a_file_that_does_not_gives_the_reason(self):
        reason = ni.front_check(self.put("broken.jpg", jpeg()[:200]))
        self.assertRegex(reason, "^could not read this as an image: ")
        self.assertEqual(ni.front_check(self.put("scan.tif", b"II*\x00" + bytes(64))),
                         "could not read this as an image: not a photo in an accepted format")

    def test_over_the_fronts_pixel_ceiling(self):
        # The front's ceiling, told from the header (ML-19 D38): 64 x 48 is over a 3,000-pixel one.
        self.assertEqual(ni.front_check(self.put("big.jpg", jpeg()), max_pixels=3000),
                         "this photo has too many pixels; the limit is 3000 pixels")


class Command(unittest.TestCase):
    """The commands as P6 and P7 run them, through main()."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "photos" / "trip").mkdir(parents=True)
        (self.tmp / "dest").mkdir()
        (self.tmp / "photos" / "trip" / "a.jpg").write_bytes(jpeg("GM1910", "2023:06:28 15:09:43"))
        (self.tmp / "photos" / "notes.txt").write_text("not a photo")

    def test_names_walks_the_folders_photos_and_writes_the_map(self):
        out = self.tmp / "map.csv"
        code = ni.main(["names", str(self.tmp / "photos"), "--dest", str(self.tmp / "dest"), "--map", str(out)])
        self.assertEqual(code, 0)
        with out.open(newline="") as f:
            self.assertEqual([r["new"] for r in csv.DictReader(f)], ["20230628_150943_GM1910_ood_negative.jpg"])

    def test_names_of_a_batchs_kept_photos_only_timed_by_the_originals_own_name(self):
        """P7's path from a scan batch: the kept list's KEEP lines, never an overlay or a dropped candidate, each timed
        from its original's own file name, not the dated folder its review/ copy's flat name starts with."""
        batch = self.tmp / "batch"
        (batch / "review").mkdir(parents=True)
        rows = ["photo,kind,mask_area_any,seg_fallback,verdict,probe,seconds"]
        for rel, kind in (("20190820_200454 trip/IMG_20260505_110109.jpg", "segmenter"),
                          ("20190820_200454 trip/IMG_20260505_120000.jpg", "guard"),
                          ("other/plain.jpg", "none")):
            rows.append(f"{rel},{kind},0.05,0,REFUSED (out of distribution),0.9,9.0")
            if kind != "none":
                flat = rel.replace("/", "__")
                (batch / "review" / flat).write_bytes(jpeg())
                (batch / "review" / f"{flat}.overlay.jpg").write_bytes(jpeg())
        (batch / "results.csv").write_text("\n".join(rows) + "\n")
        (batch / "kept.txt").write_text("# group 1: 2 photos\n"
                                        "keep  20190820_200454 trip__IMG_20260505_110109.jpg\n"
                                        "drop  20190820_200454 trip__IMG_20260505_120000.jpg\n")
        out = self.tmp / "map.csv"
        code = ni.main(["names", "--kept", str(batch), "--dest", str(self.tmp / "dest"), "--map", str(out)])
        self.assertEqual(code, 0)
        with out.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["original"], r["new"], r["time_source"]) for r in rows],
                         [(str(batch / "review" / "20190820_200454 trip__IMG_20260505_110109.jpg"),
                           "20260505_110109_unknown_ood_negative.jpg", "name")])

    def test_front_check_exits_1_when_a_photo_does_not_canonicalize(self):
        photos = self.tmp / "photos"
        self.assertEqual(ni.main(["front-check", str(photos)]), 0)
        (photos / "cut.jpg").write_bytes(jpeg()[:200])
        self.assertEqual(ni.main(["front-check", str(photos)]), 1)


if __name__ == "__main__":
    unittest.main()
