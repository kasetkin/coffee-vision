"""coffeecv.negative_review (ticket ML-44 P2, D14): a scan batch's candidates in near-duplicate groups, the review page,
the kept list's first state, and the list read back (coffeecv.scan_batch.kept_photos). Plain unittest, on batch
folders made here as scripts/find_false_positives.py lays them out; needs exiftool.

    python -m unittest discover -s tests -p 'test_negative_review.py'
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

from coffeecv import negative_review as nr
from coffeecv import scan_batch as sb

FIELDS = ["photo", "kind", "mask_area_any", "seg_fallback", "verdict", "probe", "seconds"]


def scene(seed: int, size=(96, 64)) -> np.ndarray:
    """A picture of its own: smooth blobs, so a recompressed or downscaled copy still correlates."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (4, 6, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize(size, Image.Resampling.BICUBIC))


def jpeg(pixels: np.ndarray, model: str | None = None, shot: str | None = None, quality=90) -> bytes:
    exif = Image.Exif()
    if model is not None:
        exif[0x0110] = model
    if shot is not None:
        exif.get_ifd(0x8769)[0x9003] = shot
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", exif=exif.tobytes(), quality=quality)
    return buf.getvalue()


class Batch(unittest.TestCase):
    """A batch folder: results.csv, and each candidate's photo and overlay in review/."""

    def setUp(self):
        self.batch = Path(tempfile.mkdtemp()) / "batch"
        (self.batch / "review").mkdir(parents=True)
        self.rows = []

    def put(self, rel: str, data: bytes, kind="segmenter", area=0.05, mtime: datetime | None = None) -> str:
        """A photo answered at `rel` under the photos folder; a candidate's copy and overlay go to review/."""
        self.rows.append({"photo": rel, "kind": kind, "mask_area_any": f"{area:.6f}", "seg_fallback": 0,
                          "verdict": "REFUSED (out of distribution)", "probe": "0.1000", "seconds": "9.00"})
        flat = rel.replace("/", "__")
        if kind != "none":
            path = self.batch / "review" / flat
            path.write_bytes(data)
            Image.new("RGB", (8, 8)).save(self.batch / "review" / f"{flat}.overlay.jpg")
            if mtime is not None:
                os.utime(path, (mtime.timestamp(), mtime.timestamp()))
        self.write_results()
        return flat

    def write_results(self):
        with open(self.batch / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows)

    def groups(self) -> list[list[str]]:
        return [[c.name for c in g] for g in nr.group_candidates(self.batch)]


class Groups(Batch):
    def test_shots_3_s_apart_on_one_camera_chain_into_one_group(self):
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        b = self.put("b.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 11:01:03"))
        c = self.put("c.jpg", jpeg(scene(3), "Pixel 9 Pro", "2026:05:05 11:01:06"))
        d = self.put("d.jpg", jpeg(scene(4), "Pixel 9 Pro", "2026:05:05 11:01:10"))
        self.assertEqual(self.groups(), [[a, b, c], [d]])

    def test_two_cameras_at_one_second_are_two_groups(self):
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        b = self.put("b.jpg", jpeg(scene(2), "GM1910", "2026:05:05 11:01:00"))
        self.assertEqual(sorted(self.groups()), [[a], [b]])

    def test_the_time_in_the_original_name_groups_without_exif(self):
        a = self.put("day/IMG_20260505_110100.jpg", jpeg(scene(1)))
        b = self.put("day/IMG_20260505_110102.jpg", jpeg(scene(2)))
        self.assertEqual(self.groups(), [[a, b]])

    def test_the_time_is_the_original_files_own_not_its_dated_folders(self):
        """review/'s copy is named folder__file: a date and time in the folder's name is not the photo's."""
        a = self.put("20190820_200454 trip/IMG_20260505_110100.jpg", jpeg(scene(1)))
        b = self.put("20190820_200454 trip/IMG_20260505_120000.jpg", jpeg(scene(2)))
        self.assertEqual(sorted(self.groups()), [[a], [b]])

    def test_the_modification_time_never_groups(self):
        """A folder copied at once gives every photo one modification time."""
        when = datetime(2026, 12, 1, 9, 0, 0)
        a = self.put("a.jpg", jpeg(scene(1)), mtime=when)
        b = self.put("b.jpg", jpeg(scene(2)), mtime=when)
        self.assertEqual(sorted(self.groups()), [[a], [b]])

    def test_a_copy_groups_by_similarity_whatever_its_time(self):
        """A messenger's copy: downscaled, recompressed, its EXIF gone."""
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        small = np.asarray(Image.fromarray(scene(1)).resize((48, 32), Image.Resampling.BILINEAR))
        b = self.put("sent/b.jpg", jpeg(small, quality=60))
        c = self.put("c.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 18:00:00"))
        self.assertEqual(self.groups(), [[a, b], [c]])

    def test_a_near_duplicate_groups_by_default_whatever_its_time(self):
        """D14's near-duplicates: a second shot of one scene, short of find_duplicates' 0.97 for a copy."""
        from coffeecv import find_duplicates as fd
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        shifted = np.roll(scene(1), 4, axis=1)
        b = self.put("b.jpg", jpeg(shifted, "Pixel 9 Pro", "2026:05:05 15:00:00"))
        score = fd.similarity(fd.signature(self.batch / "review" / a), fd.signature(self.batch / "review" / b))[0]
        self.assertTrue(nr.NEAR_DUPLICATE <= score < fd.THRESHOLD, score)
        self.assertEqual(self.groups(), [[a, b]])

    def test_a_turned_copy_groups(self):
        """A copy with its rotation baked into the pixels (find_duplicates' 8 rotations and mirrorings)."""
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        b = self.put("b.jpg", jpeg(np.ascontiguousarray(np.rot90(scene(1)))))
        self.assertEqual(self.groups(), [[a, b]])


class KeptList(Batch):
    def setUp(self):
        super().setUp()
        self.a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        self.b = self.put("b.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 11:01:02"))
        self.c = self.put("c.jpg", jpeg(scene(3), "Pixel 9 Pro", "2026:05:05 12:00:00"), kind="guard", area=0.001)
        self.put("d.jpg", jpeg(scene(4)), kind="none")

    def kept(self) -> list[str]:
        return [p.name for p in sb.kept_photos(self.batch)]

    def test_first_state_one_photo_kept_per_group(self):
        nr.build(self.batch)
        self.assertEqual(self.kept(), [self.a, self.c])
        self.assertTrue(all((self.batch / "review" / n).is_file() for n in self.kept()))

    def edit(self, old: str, new: str):
        path = self.batch / "kept.txt"
        text = path.read_text()
        self.assertEqual(text.count(old), 1)
        path.write_text(text.replace(old, new))

    def test_the_owners_edits_read_back(self):
        """Keeps more of a group, drops one with beans (D7)."""
        nr.build(self.batch)
        self.edit(f"drop  {self.b}", f"keep  {self.b}")
        self.edit(f"keep  {self.c}", f"drop  {self.c}")
        self.assertEqual(self.kept(), [self.a, self.b])

    def test_a_line_the_reader_does_not_know_is_an_error(self):
        nr.build(self.batch)
        for old, new in ((f"drop  {self.b}", f"kepp  {self.b}"),           # a typo in the word
                         (f"drop  {self.b}", "keep  gone.jpg"),             # no such photo in review/
                         (f"drop  {self.b}", f"keep  {self.a}")):           # listed twice
            with self.subTest(new=new):
                text = (self.batch / "kept.txt").read_text()
                self.edit(old, new)
                with self.assertRaises(ValueError):
                    sb.kept_photos(self.batch)
                (self.batch / "kept.txt").write_text(text)

    def test_a_rebuild_keeps_the_owners_list_and_adds_what_the_scan_found_since(self):
        nr.build(self.batch)
        self.edit(f"keep  {self.c}", f"drop  {self.c}")
        e = self.put("e.jpg", jpeg(scene(5), "Pixel 9 Pro", "2026:05:05 11:01:04"))   # joins a and b's group
        f = self.put("f.jpg", jpeg(scene(6), "Pixel 9 Pro", "2026:05:05 15:00:00"))   # a group of its own
        nr.build(self.batch)
        self.assertEqual(self.kept(), [self.a, f])
        text = (self.batch / "kept.txt").read_text()
        self.assertIn(f"drop  {e}", text)
        self.assertIn(f"drop  {self.c}", text)


class Page(Batch):
    """review.html: every candidate's overlay, its group, kind and mask area, and its word in the kept list."""

    def page(self) -> dict:
        from html.parser import HTMLParser
        from urllib.parse import unquote
        found = {"img": [], "kept": {}, "group": [], "text": ""}

        class P(HTMLParser):
            def handle_starttag(self, tag, attrs):
                a = dict(attrs)
                if tag == "img":
                    found["img"].append(unquote(a["src"]))
                if tag == "section":
                    found["group"].append([])
                if tag == "figure":
                    found["group"][-1].append(a["data-name"])
                    found["kept"][a["data-name"]] = a["data-list"] == "keep"
                if tag in ("input", "button", "script"):
                    found["controls"] = True

            def handle_data(self, data):
                found["text"] += data

        P().feed((self.batch / "review.html").read_text())
        return found

    def test_the_page_shows_each_group_with_its_overlays_kind_and_mask_area(self):
        a = self.put("x/a b#1.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"), area=0.0512)
        b = self.put("b.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 11:01:02"), kind="both", area=0.3)
        c = self.put("c.jpg", jpeg(scene(3), "Pixel 9 Pro", "2026:05:05 12:00:00"), kind="guard", area=0.0)
        nr.build(self.batch)
        p = self.page()
        self.assertEqual(p["group"], [[a, b], [c]])
        self.assertEqual(sorted(p["img"]), sorted(f"review/{n}.overlay.jpg" for n in (a, b, c)))
        for text in ("5.12%", "30.00%", "0.00%", "segmenter", "both", "guard"):
            self.assertIn(text, p["text"])
        self.assertEqual(p["kept"], {a: True, b: False, c: True})

    def test_the_page_shows_the_list_and_has_nothing_to_save(self):
        """The owner edits kept.txt itself (D14): a browser's download would land in Downloads, not beside the page."""
        self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        nr.build(self.batch)
        p = self.page()
        self.assertNotIn("controls", p)
        self.assertIn("edit kept.txt", p["text"])

    def test_the_page_follows_the_owners_list(self):
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        b = self.put("b.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 11:01:02"))
        nr.build(self.batch)
        (self.batch / "kept.txt").write_text(f"drop  {a}\nkeep  {b}\n")
        nr.build(self.batch)
        self.assertEqual(self.page()["kept"], {a: False, b: True})

    def test_the_page_is_refused_where_git_would_publish_it(self):
        """R1: the candidates' names carry dates, places and people's names."""
        from coffeecv.config import REPO_ROOT
        with self.assertRaises(ValueError):
            nr.build(REPO_ROOT / "docs" / "no_such_batch")


class EntryPoint(Batch):
    def test_the_command_writes_the_page_and_the_list(self):
        a = self.put("a.jpg", jpeg(scene(1), "Pixel 9 Pro", "2026:05:05 11:01:00"))
        self.put("b.jpg", jpeg(scene(2), "Pixel 9 Pro", "2026:05:05 11:01:02"))
        out = io.StringIO()
        from contextlib import redirect_stdout
        with redirect_stdout(out):
            self.assertEqual(nr.main([str(self.batch), "--jobs", "1"]), 0)
        self.assertIn("2 candidates in 1 groups, 1 kept", out.getvalue())
        self.assertTrue((self.batch / "review.html").is_file())
        self.assertEqual(sb.kept_photos(self.batch), [self.batch / "review" / a])
