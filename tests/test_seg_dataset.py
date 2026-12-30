"""The segmenter dataset builder (ticket ML-5 P5; D11-D13, D16). Plain unittest.

    python -m unittest discover -s tests -p 'test_seg_dataset.py'

`assign` is tested on synthetic photo records; the committed labels/ml5/seg_dataset.yaml is checked as it is
(git-tracked only), and against the photos when they are checked out (@real_data).
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import yaml

from coffeecv import seg_dataset as sd
from coffeecv.config import REPO_ROOT, RunConfig

from tests._tiers import real_data

PARAMS = sd.Params(seed=5, split={"train": 0.60, "validation": 0.15, "test": 0.25})
T0 = datetime(2026, 9, 11, 13, 0, 0)


def photo(path: str, source: str, sha: str | None = None, **kw) -> dict:
    """A candidate record as `scan` returns it; the sha256 defaults to one unique to the path."""
    rec = {"path": path, "sha256": sha or hashlib.sha256(path.encode()).hexdigest(), "source": source, "time": None,
           "url": ""}
    if source == "pool":
        rec["folder"] = path.split("/")[1]
    if source == "negative":
        rec.setdefault("batch", "b1")
    rec.update(kw)
    return rec


def positives(n: int, prefix: str = "sp") -> list[dict]:
    return [photo(f"dataset/segmenter_positives/{prefix}{i:03d}.jpg", "segmenter_positive") for i in range(n)]


def pool(folder: str, n: int) -> list[dict]:
    return [photo(f"dataset/{folder}/class_001__X/p{i:03d}.jpg", "pool") for i in range(n)]


def by_source(entries: list[dict]) -> Counter:
    return Counter(e["source"] for e in entries)


class PoolDraw(unittest.TestCase):
    def test_draws_as_many_pool_photos_as_segmenter_positives(self):
        out = sd.assign(positives(10) + pool("a", 30) + pool("b", 30), [], PARAMS)
        self.assertEqual(by_source(out), {"segmenter_positive": 10, "pool": 10})

    def test_draw_is_proportional_to_folder_size(self):
        out = sd.assign(positives(20) + pool("big", 75) + pool("small", 25), [], PARAMS)
        self.assertEqual(Counter(e["path"].split("/")[1] for e in out if e["source"] == "pool"),
                         {"big": 15, "small": 5})

    def test_skips_pool_photos_byte_identical_to_a_segmenter_positive(self):
        sp = positives(3)
        copies = [photo(f"dataset/a/class_001__X/c{i}.jpg", "pool", sha=p["sha256"]) for i, p in enumerate(sp)]
        out = sd.assign(sp + copies + pool("a", 3), [], PARAMS)
        self.assertFalse({e["path"] for e in out} & {c["path"] for c in copies})
        self.assertEqual(by_source(out)["pool"], 3)


WHOLE = sd.Params(seed=5, split=PARAMS.split, whole_folders=("w",))


class WholeFolders(unittest.TestCase):
    """The owner, 2026-11-04 (amending D12): a pool folder named in whole_folders joins in full, on every build,
    and does not count toward the draw, which matches the segmenter positives with the other folders' photos."""

    def folder(self, out, name):
        return [e for e in out if e["source"] == "pool" and e["folder"] == name]

    def test_a_whole_folder_joins_in_full_and_the_draw_matches_the_positives_without_it(self):
        out = sd.assign(positives(10) + pool("a", 30) + pool("w", 25), [], WHOLE)
        self.assertEqual((len(self.folder(out, "w")), len(self.folder(out, "a"))), (25, 10))
        self.assertTrue(all(e["split"] in sd.SPLITS for e in out))

    def test_a_whole_folder_skips_copies_of_segmenter_positives(self):
        sp = positives(3)
        copy = photo("dataset/w/class_001__X/copy.jpg", "pool", sha=sp[0]["sha256"])
        out = sd.assign(sp + pool("a", 5) + pool("w", 4) + [copy], [], WHOLE)
        self.assertNotIn(copy["path"], {e["path"] for e in out})
        self.assertEqual(len(self.folder(out, "w")), 4)

    def test_a_folder_named_after_its_photos_were_drawn_keeps_them_and_adds_the_rest(self):
        data = positives(20) + pool("a", 60) + pool("w", 40)
        first = stored(sd.assign(data, [], PARAMS))
        drawn_w = [e for e in first if e["source"] == "pool" and e["folder"] == "w"]
        self.assertTrue(0 < len(drawn_w) < 40)
        out = stored(sd.assign(data, first, WHOLE))
        self.assertEqual([e for e in out if e["path"] in {f["path"] for f in first}], first)   # append-only
        self.assertEqual((len(self.folder(out, "w")), len(self.folder(out, "a"))), (40, 20))

    def test_a_photo_new_to_a_whole_folder_joins_on_the_next_build(self):
        data = positives(10) + pool("a", 30) + pool("w", 5)
        first = stored(sd.assign(data, [], WHOLE))
        new = photo("dataset/w/class_002__Y/new.jpg", "pool")
        out = sd.assign(data + [new], first, WHOLE)
        self.assertIn(new["path"], {e["path"] for e in out})
        self.assertEqual(len(self.folder(out, "a")), 10)

    def test_params_read_whole_folders_and_record_them(self):
        p = sd.Params.from_config({"seed": 5, "split": PARAMS.split, "whole_folders": ["w"]})
        self.assertEqual((p.whole_folders, p.as_meta()["whole_folders"]), (("w",), ["w"]))
        self.assertEqual(sd.Params.from_config({"seed": 5, "split": PARAMS.split}).whole_folders, ())
        with self.assertRaisesRegex(ValueError, "whole_folders"):
            sd.Params.from_config({"seed": 5, "split": PARAMS.split, "whole_folder": ["w"]})

    def test_naming_a_whole_folder_is_not_another_build(self):
        self.assertTrue(WHOLE.same_build({"seed": 5, "split": PARAMS.split, "group_seconds": 3}))
        self.assertFalse(WHOLE.same_build({"seed": 6, "split": PARAMS.split}))


def split_counts(entries: list[dict], **match) -> dict:
    return dict(Counter(e["split"] for e in entries if all(e.get(k) == v for k, v in match.items())))


class Split(unittest.TestCase):
    def test_sixty_fifteen_twenty_five_within_each_source(self):
        out = sd.assign(positives(100) + pool("a", 300), [], PARAMS)
        for source in ("segmenter_positive", "pool"):
            self.assertEqual(split_counts(out, source=source), {"train": 60, "validation": 15, "test": 25})

    def test_negatives_split_within_each_batch(self):
        # Ticket ML-8 D9: no scenario tag; a batch's subfolders are not strata.
        negs = [photo(f"dataset/ood_negatives/{b}/{sub}/n{i}.jpg", "negative", batch=b)
                for b, sub in (("b1", "empty_tray"), ("b1", "ground_coffee"), ("b2", "empty_tray"))
                for i in range(20)]
        out = sd.assign(negs, [], PARAMS)
        self.assertEqual(split_counts(out, batch="b1"), {"train": 24, "validation": 6, "test": 10})
        self.assertEqual(split_counts(out, batch="b2"), {"train": 12, "validation": 3, "test": 5})

    def test_the_same_seed_gives_the_same_split(self):
        data = positives(40) + pool("a", 80)
        self.assertEqual(sd.assign(data, [], PARAMS), sd.assign(data, [], PARAMS))
        other = sd.assign(data, [], sd.Params(seed=6, split=PARAMS.split))
        self.assertNotEqual([e["split"] for e in sd.assign(data, [], PARAMS)], [e["split"] for e in other])


def at(seconds: float, clock: str = "utc") -> tuple:
    return (clock, T0 + timedelta(seconds=seconds))


def entry(entries: list[dict], path: str) -> dict:
    return next(e for e in entries if e["path"] == path)


class Groups(unittest.TestCase):
    def setUp(self):
        self.background = positives(40, prefix="bg") + pool("a", 200)

    def assert_one_group(self, out: list[dict], paths: list[str]):
        got = {(entry(out, p)["group"], entry(out, p)["split"]) for p in paths}
        self.assertEqual(len(got), 1, got)
        self.assertEqual(got.pop()[0], min(paths))

    def test_byte_identical_files_are_one_group(self):
        a = photo("dataset/segmenter_positives/x1.jpg", "segmenter_positive", sha="a" * 64)
        b = photo("dataset/ood_positives_internet/beans/x2.jpg", "internet_positive", sha="a" * 64)
        out = sd.assign(self.background + [a, b], [], PARAMS)
        self.assert_one_group(out, [a["path"], b["path"]])

    def test_shots_chain_while_each_is_within_3_s_of_the_last(self):
        burst = [photo(f"dataset/segmenter_positives/t{i}.jpg", "segmenter_positive", time=at(s))
                 for i, s in enumerate((0, 2, 5, 9))]
        out = sd.assign(self.background + burst, [], PARAMS)
        self.assert_one_group(out, [b["path"] for b in burst[:3]])
        self.assertNotEqual(entry(out, burst[3]["path"])["group"], entry(out, burst[0]["path"])["group"])

    def test_shots_of_one_session_a_minute_apart_are_their_own_groups(self):
        """ADR 0029: within a session each shot is set up anew, so only a double press groups."""
        shots = [photo(f"dataset/segmenter_positives/m{i}.jpg", "segmenter_positive", time=at(s))
                 for i, s in enumerate((0, 30, 60, 100))]
        out = sd.assign(self.background + shots, [], PARAMS)
        self.assertEqual(len({entry(out, s["path"])["group"] for s in shots}), 4)

    def test_times_on_different_clocks_never_group(self):
        a = photo("dataset/segmenter_positives/c1.jpg", "segmenter_positive", time=at(0, "utc"))
        b = photo("dataset/segmenter_positives/c2.jpg", "segmenter_positive", time=at(0, "local OnePlus KB2005"))
        out = sd.assign(self.background + [a, b], [], PARAMS)
        self.assertNotEqual(entry(out, a["path"])["group"], entry(out, b["path"])["group"])

    def test_a_negative_shot_seconds_after_a_bean_photo_is_another_subject(self):
        sp = photo("dataset/segmenter_positives/b.jpg", "segmenter_positive", time=at(0))
        neg = photo("dataset/ood_negatives/b1/empty_tray/n.jpg", "negative", time=at(30))
        out = sd.assign(self.background + [sp, neg], [], PARAMS)
        self.assertNotEqual(entry(out, sp["path"])["group"], entry(out, neg["path"])["group"])

    def test_negatives_of_two_batches_shot_seconds_apart_are_two_subjects(self):
        a = photo("dataset/ood_negatives/b1/t1/n.jpg", "negative", batch="b1", time=at(0))
        b = photo("dataset/ood_negatives/b2/t1/n.jpg", "negative", batch="b2", time=at(30))
        out = sd.assign(self.background + [a, b], [], PARAMS)
        self.assertNotEqual(entry(out, a["path"])["group"], entry(out, b["path"])["group"])

    def test_negatives_of_one_batch_shot_seconds_apart_are_one_subject(self):
        # Ticket ML-8 D9, R8: with no tag, a batch is the negatives' one subject.
        a = photo("dataset/ood_negatives/b1/empty_tray/n.jpg", "negative", time=at(0))
        b = photo("dataset/ood_negatives/b1/green_legume/n.jpg", "negative", time=at(sd.GROUP_SECONDS))
        out = sd.assign(self.background + [a, b], [], PARAMS)
        self.assert_one_group(out, [a["path"], b["path"]])

    def test_a_group_across_sources_shares_one_split(self):
        sp = [photo(f"dataset/segmenter_positives/s{i}.jpg", "segmenter_positive", time=at(1000 * i))
              for i in range(40)]
        pl = [photo(f"dataset/a/class_001__X/q{i}.jpg", "pool", time=at(1000 * i + sd.GROUP_SECONDS))
              for i in range(40)]
        out = sd.assign(sp + pl, [], PARAMS)
        for s, q in zip(sp, pl):
            if q["path"] in {e["path"] for e in out}:
                self.assert_one_group(out, [s["path"], q["path"]])

    def test_photos_from_one_source_url_are_one_group(self):
        negs = [photo(f"dataset/ood_negatives/b1/t1/u{i}.jpg", "negative", url="https://example.org/a.jpg")
                for i in range(2)]
        out = sd.assign(self.background + negs, [], PARAMS)
        self.assert_one_group(out, [n["path"] for n in negs])

    def test_photos_the_owner_ties_by_hand_are_one_group_across_clocks(self):
        # Ticket ML-6 D11 (b): one hopper shot by an iPhone (UTC) and a OnePlus (local clock) 28 s apart.
        iphone = photo("dataset/segmenter_positives/IMG_7252.HEIC", "segmenter_positive", time=at(0))
        oneplus = [photo(f"dataset/segmenter_positives/IMG_{i}.jpg", "segmenter_positive",
                         time=at(5 * 3600 + 28 + 2 * i, "local OnePlus KB2005")) for i in range(2)]
        shots = [iphone, *oneplus]
        out = sd.assign(self.background + shots, [], PARAMS, ties=[[s["path"] for s in shots]])
        self.assert_one_group(out, [s["path"] for s in shots])

    def test_a_tie_naming_a_photo_not_drawn_ties_the_rest(self):
        a, b = positives(2, prefix="tie")
        out = sd.assign(self.background + [a, b], [], PARAMS,
                        ties=[[a["path"], b["path"], "dataset/a/class_001__X/not_drawn.jpg"]])
        self.assert_one_group(out, [a["path"], b["path"]])


class SplitUnitsFile(unittest.TestCase):
    """labels/ml5/split_units.yaml: photos the owner ties into one split unit by hand (ticket ML-6 D11)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "split_units.yaml"

    def tearDown(self):
        self.dir.cleanup()

    def write(self, units: list[dict]) -> None:
        self.path.write_text(yaml.safe_dump({"split_units": units}, sort_keys=False))

    def test_reads_each_units_photos(self):
        self.write([{"why": "one hopper, two phones", "photos": ["dataset/a.jpg", "dataset/b.jpg"]}])
        self.assertEqual(sd.load_split_units(self.path, known={"dataset/a.jpg", "dataset/b.jpg"}),
                         [["dataset/a.jpg", "dataset/b.jpg"]])

    def test_refuses_a_path_the_data_does_not_have(self):
        self.write([{"why": "typo", "photos": ["dataset/a.jpg", "dataset/a.jpeg"]}])
        with self.assertRaisesRegex(ValueError, "dataset/a.jpeg"):
            sd.load_split_units(self.path, known={"dataset/a.jpg"})

    def test_refuses_a_unit_of_one_photo_or_without_a_reason(self):
        for unit in ({"why": "alone", "photos": ["dataset/a.jpg"]}, {"photos": ["dataset/a.jpg", "dataset/b.jpg"]}):
            self.write([unit])
            with self.subTest(unit=unit), self.assertRaises(ValueError):
                sd.load_split_units(self.path, known={"dataset/a.jpg", "dataset/b.jpg"})

    def test_no_file_is_no_ties(self):
        self.assertEqual(sd.load_split_units(Path(self.dir.name) / "absent.yaml", known=set()), [])


def stored(entries: list[dict]) -> list[dict]:
    """Entries as the file stores them: no shot time or URL."""
    return [{k: v for k, v in e.items() if k not in ("time", "url")} for e in entries]


class AppendOnly(unittest.TestCase):
    def setUp(self):
        self.data = positives(40) + pool("a", 150) + pool("b", 50)
        self.first = stored(sd.assign(self.data, [], PARAMS))

    def test_a_rebuild_on_the_same_data_changes_nothing(self):
        self.assertEqual(stored(sd.assign(self.data, self.first, PARAMS)), self.first)

    def test_a_new_segmenter_positive_is_added_and_the_pool_tops_up_by_one(self):
        new = positives(1, prefix="new")
        out = stored(sd.assign(self.data + new, self.first, PARAMS))
        self.assertEqual([e for e in out if e["path"] in {f["path"] for f in self.first}], self.first)
        self.assertEqual(by_source(out), {"segmenter_positive": 41, "pool": 41})
        self.assertIn(entry(out, new[0]["path"])["split"], sd.SPLITS)

    def test_a_new_photo_joins_its_groups_split_and_keeps_the_groups_name(self):
        data = [dict(p, time=at(1000 * i)) for i, p in enumerate(positives(40))] + pool("a", 100)
        first = stored(sd.assign(data, [], PARAMS))
        old = data[7]
        new = photo("dataset/segmenter_positives/a_new.jpg", "segmenter_positive", time=at(7000 + sd.GROUP_SECONDS))
        out = sd.assign(data + [new], first, PARAMS)
        self.assertEqual((entry(out, new["path"])["split"], entry(out, new["path"])["group"]),
                         (entry(first, old["path"])["split"], entry(first, old["path"])["group"]))

    def test_refuses_a_listed_photo_gone_from_the_data(self):
        with self.assertRaisesRegex(ValueError, "append-only"):
            sd.assign(self.data[1:], self.first, PARAMS)

    def test_refuses_a_listed_photo_whose_bytes_changed(self):
        changed = [dict(self.data[0], sha256="f" * 64)] + self.data[1:]
        with self.assertRaisesRegex(ValueError, "append-only"):
            sd.assign(changed, self.first, PARAMS)

    def test_refuses_a_new_photo_that_joins_groups_in_two_splits(self):
        # Listed shots just over GROUP_SECONDS apart: each its own group, a short bridge away from the next.
        data = [dict(p, time=at((sd.GROUP_SECONDS + 2) * i)) for i, p in enumerate(positives(40))] + pool("a", 100)
        first = stored(sd.assign(data, [], PARAMS))
        by_split = {}
        for p in data[:40]:
            by_split.setdefault(entry(first, p["path"])["split"], p)
        a, b = by_split["train"], by_split["test"]
        bridge = [photo(f"dataset/segmenter_positives/z{i}.jpg", "segmenter_positive", time=(a["time"][0], s))
                  for i, s in enumerate(_steps(a["time"][1], b["time"][1]))]
        with self.assertRaisesRegex(ValueError, "two splits"):
            sd.assign(data + bridge, first, PARAMS)


def _steps(t0: datetime, t1: datetime) -> list[datetime]:
    """Times every GROUP_SECONDS from t0 to t1, so the shots chain the two into one group."""
    lo, hi, step = min(t0, t1), max(t0, t1), timedelta(seconds=sd.GROUP_SECONDS)
    out, t = [], lo + step
    while t < hi:
        out.append(t)
        t += step
    return out


class ShotTime(unittest.TestCase):
    def test_exif_time_with_its_offset_is_utc(self):
        exif = {"DateTimeOriginal": "2026:09:11 18:00:00", "OffsetTimeOriginal": "+05:00", "Model": "G8441"}
        self.assertEqual(sd.shot_time(exif, "PIC_20260911_180000.JPG"), ("utc", T0))

    def test_exif_time_without_an_offset_is_that_cameras_local_clock(self):
        exif = {"DateTimeOriginal": "2026:10:08 09:28:17", "Make": "OnePlus", "Model": "KB2005"}
        self.assertEqual(sd.shot_time(exif, "IMG_20261008_092817.jpg"),
                         ("local OnePlus KB2005", datetime(2026, 10, 8, 9, 28, 17)))

    def test_without_exif_every_file_name_is_read_on_one_local_clock(self):
        # Ticket ML-8 D2: no camera column, so a Pixel's UTC file names are no longer told apart.
        for name in ("PXL_20260911_130000123.jpg", "PIC_20260911_130000.JPG", "IMG_20260911_130000.jpg"):
            with self.subTest(name=name):
                self.assertEqual(sd.shot_time({}, name), (sd.FILE_NAME_CLOCK, T0))
        self.assertNotIn(sd.FILE_NAME_CLOCK, ("utc", "local"))

    def test_no_exif_time_and_no_time_in_the_name_is_none(self):
        self.assertIsNone(sd.shot_time({}, "internet_beans_001.jpg"))


class Reader(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "seg_dataset.yaml"
        negs = [photo(f"dataset/ood_negatives/b1/empty_tray/n{i}.jpg", "negative") for i in range(4)]
        self.entries = stored(sd.assign(positives(4) + pool("a", 8) + negs, [], PARAMS))

    def tearDown(self):
        self.dir.cleanup()

    def write_photos(self, photos: list[dict]) -> None:
        self.path.write_text(yaml.safe_dump({"meta": {}, "photos": photos}, sort_keys=False))

    def test_reads_back_what_was_written(self):
        sd.write_seg_dataset(PARAMS, self.entries, self.path)
        self.assertEqual(sd.load_seg_dataset(self.path), self.entries)

    def test_the_header_and_meta_state_the_shares_and_seconds_it_was_built_with(self):
        params = sd.Params(seed=5, split={"train": 0.7, "validation": 0.1, "test": 0.2})
        with mock.patch.object(sd, "GROUP_SECONDS", 90):
            sd.write_seg_dataset(params, self.entries, self.path)
        text = self.path.read_text()
        self.assertIn("70/10/20 within each source", text)
        self.assertIn("shots within 90 s", text)
        meta, _ = sd.read_seg_dataset(self.path)
        self.assertEqual(meta, {"seed": 5, "split": {"train": 0.7, "validation": 0.1, "test": 0.2},
                                "group_seconds": 90})

    def test_refuses_a_negative_without_its_batch(self):
        bad = [dict(e) for e in self.entries]
        del next(e for e in bad if e["source"] == "negative")["batch"]
        self.write_photos(bad)
        with self.assertRaisesRegex(ValueError, "missing batch"):
            sd.load_seg_dataset(self.path)

    def test_writes_no_tag(self):
        # Ticket ML-8 D9: a record that still carries a tag does not write it.
        sd.write_seg_dataset(PARAMS, [dict(e, tag="t1") for e in self.entries], self.path)
        self.assertNotIn("tag", self.path.read_text())

    def test_refuses_a_split_not_written_out_in_full(self):
        self.write_photos([dict(self.entries[0], split="val")] + self.entries[1:])
        with self.assertRaisesRegex(ValueError, "split 'val'"):
            sd.load_seg_dataset(self.path)

    def test_refuses_a_path_listed_twice(self):
        self.write_photos(self.entries + self.entries[:1])
        with self.assertRaisesRegex(ValueError, "listed twice"):
            sd.load_seg_dataset(self.path)


class CommittedFile(unittest.TestCase):
    """labels/ml5/seg_dataset.yaml as committed (git-tracked, no photos needed)."""

    @classmethod
    def setUpClass(cls):
        cls.meta, cls.photos = sd.read_seg_dataset()

    def test_no_group_in_two_splits(self):
        splits = defaultdict(set)
        for e in self.photos:
            splits[e["group"]].add(e["split"])
        self.assertEqual({g: s for g, s in splits.items() if len(s) > 1}, {})

    def test_no_test_sha256_in_training_or_validation(self):
        test = {e["sha256"] for e in self.photos if e["split"] == "test"}
        self.assertEqual([e["path"] for e in self.photos if e["split"] != "test" and e["sha256"] in test], [])

    def test_byte_identical_photos_share_a_group(self):
        groups = defaultdict(set)
        for e in self.photos:
            groups[e["sha256"]].add(e["group"])
        self.assertEqual({s: g for s, g in groups.items() if len(g) > 1}, {})

    def test_every_source_in_full_and_as_many_pool_photos_as_segmenter_positives(self):
        # Ticket ML-6 §3.4 (ML-5 D3/D12/D16, ML-6 D1 (a)): 136 segmenter positives, 585 negatives in three
        # batches, 12 internet. The 2026-10-17 batch added 10 positives and topped the pool draw up to match;
        # 2026-10-18 added 27 user_realworld negatives; 2026-10-21 3 positives, the pool draw's 3, and 1 negative;
        # 2026-10-24 the 6 positives moved from random_date_raccoon and the pool draw's 6; 2026-10-25 the 15 positives
        # kept out of or moved from random_date_raccoon and the pool draw's 15; then the 6 pool-excluded photos moved
        # for labelling and the pool draw's 6. internet_beans_017 was deleted from the data by the owner's call
        # (2026-10-25), its entry with it: the first exception to append-only (D11). 2026-10-26 the 10 positives whose
        # masks the owner declined and the pool draw's 10. 2026-10-27 the 44 Colombia and Guatemala positives (ML-13
        # D1) and the pool draw's 44. 2026-10-28 32 Brazil and Kenya positives and the pool draw's 32,
        # then the day's 200 MP photo, once the dataset tools read it, and the pool draw's 1. 2026-10-30 7 Brazil
        # positives and the pool draw's 7. 2026-11-02 18 Brazil and Ethiopia positives and the pool draw's 18.
        # 2026-11-03 17 Colombia positives, the pool draw's 17, and 1 user_realworld negative; then 8 more Colombia
        # positives and the pool draw's 8. Then the second exception to D11: 2 positives (byte copies of the
        # Vietnam and Indonesia example photos) and the cappuccino negative left with OPS-16's example photos
        # (ML-16 D3, ADR 0032); the pool keeps its 313. 2026-11-04 the 2 user_realworld negatives the owner moved
        # out of random_date_raccoon (ML-19 P6's review); then random_date_raccoon in full (whole_folders, amending
        # D12): its 140 photos not yet listed, and the draw's 17 from the other folders, which match the 311
        # segmenter positives without it. Then the owner's 10 new Brazil photos in it, the same day. 2026-11-08 the
        # owner's 87 photos of 2026-11-05 and 2026-11-06 in it (ML-16 D10, D13). 2026-11-11 the owner's 76 new
        # photos in it, a GIF among them, massimo (2) and tasty_coffee (57) in full (whole_folders), and 11
        # user_realworld negatives; 31 JPGs whose DNG or GIF twin is also in the data were moved out first (ML-25).
        # Then the owner's 40 photos of 2026-11-11 in it, class 018 among them, and 3 user_realworld negatives; then 17
        # iPhone photos the same afternoon (6 copies moved out first). 2026-11-13 the owner's 82 photos in it, the
        # first CR3s with their JPEG XL twins among them, and 3 user_realworld negatives (ML-28). 2026-11-16 the
        # owner's 20 Fold8 Ultra photos of 2026-11-15 in it, five JPEG XL DNGs with their JPEG twins (ML-31).
        # 2026-11-21 the owner's 46 photos of 2026-11-14 to 2026-11-21 in random_date_raccoon (23) and tasty_coffee
        # (23) (ML-35). 2026-11-22 the owner's 4 photos of that day in massimo (ML-36). 2026-11-28 the owner's 140
        # photos in random_date_raccoon (131) and tasty_coffee (9), a segmenter positive's RAW and JPEG twins and the
        # pool draw's 2, and a user_realworld negative's twins (ML-38). 2026-11-29 the owner removed one
        # of the 131 from the dataset, its entry dropped (ML-38 D10).
        # 2026-12-07 the owner's 85 photos in random_date_raccoon (45), tasty_coffee (3), the new random_income
        # (3, a whole folder), 32 segmenter positives with the pool draw's 32, and 2 user_realworld negatives (ML-41).
        # The same day the owner removed one of tasty_coffee's 3 from the dataset, its entry dropped (ML-41 D11).
        # 2026-12-20 85 user_realworld negatives: 49 false positives of the live models and 36 photos of cameras and
        # formats new to the negatives (ML-44).
        # 2026-12-20 2 more user_realworld negatives: the owner's lattes in a cup (ML-44).
        # 2026-12-21 the owner's 100 files of 2026-12-20: 77 in random_date_raccoon, 21 segmenter positives with the
        # pool draw's 21, and 2 user_realworld negatives, two coffee bags (ML-45).
        # 2026-12-30 the owner's photos of 2026-12-21 to 2026-12-29: 55 in random_date_raccoon, 4 in tasty_coffee, and a
        # segmenter positive with the pool draw's 1 (ML-50).
        self.assertEqual(by_source(self.photos),
                         {"segmenter_positive": 367, "pool": 1292, "negative": 725, "internet_positive": 11})
        whole = RunConfig.from_params_yaml().seg_dataset["whole_folders"]
        drawn = [e for e in self.photos if e["source"] == "pool" and e["folder"] not in whole]
        self.assertEqual(len(drawn), 367)

    def test_each_of_the_owners_split_units_is_one_group(self):
        group = {e["path"]: e["group"] for e in self.photos}
        units = sd.load_split_units()
        self.assertTrue(units)
        for unit in units:
            self.assertEqual(len({group[p] for p in unit if p in group}), 1, unit)

    def test_no_entry_has_a_tag(self):
        self.assertEqual([e["path"] for e in self.photos if "tag" in e], [])

    @real_data
    def test_every_photo_of_a_whole_folder_is_listed_or_a_copy_of_a_segmenter_positive(self):
        listed = {e["path"] for e in self.photos}
        positive = {e["sha256"] for e in self.photos if e["source"] == "segmenter_positive"}
        for folder in RunConfig.from_params_yaml().seg_dataset["whole_folders"]:
            for p in sorted((REPO_ROOT / "dataset" / folder).glob("class_*/*")):
                if p.is_file() and sd.rel(p) not in listed:
                    with self.subTest(photo=sd.rel(p)):
                        self.assertIn(sd.sha256_file(p), positive)

    def test_no_pool_photo_is_a_copy_of_a_segmenter_positive(self):
        positive = {e["sha256"] for e in self.photos if e["source"] == "segmenter_positive"}
        self.assertEqual([e["path"] for e in self.photos if e["source"] == "pool" and e["sha256"] in positive], [])

    def test_built_with_params_yaml_seed_and_shares(self):
        block = RunConfig.from_params_yaml().seg_dataset
        self.assertEqual((self.meta["seed"], self.meta["split"]), (block["seed"], block["split"]))

    def test_its_header_is_the_one_params_yaml_writes(self):
        params = sd.Params.from_config(RunConfig.from_params_yaml().seg_dataset)
        self.assertTrue(sd.SEG_DATASET_FILE.read_text().startswith(sd.header(params)))

    def test_counts_table_totals_every_photo(self):
        table = sd.counts_table(self.photos)
        print(f"\n{table}", file=sys.stderr)
        self.assertEqual(table.splitlines()[-1].split()[-1], str(len(self.photos)))


@real_data
class CommittedFileAgainstPhotos(unittest.TestCase):
    """The file against the checked-out photos (`dvc checkout dataset/*.dvc dataset/ood_negatives/*.dvc`)."""

    @classmethod
    def setUpClass(cls):
        cls.photos = sd.load_seg_dataset()
        cls.candidates = sd.scan()

    def test_every_photo_exists_with_its_bytes(self):
        bad = [e["path"] for e in self.photos if not (REPO_ROOT / e["path"]).is_file()
               or sd.sha256_file(REPO_ROOT / e["path"]) != e["sha256"]]
        self.assertEqual(bad, [])

    def test_a_rebuild_from_the_data_changes_nothing(self):
        params = sd.Params.from_config(RunConfig.from_params_yaml().seg_dataset)
        ties = sd.load_split_units(known={c["path"] for c in self.candidates})
        self.assertEqual(stored(sd.assign(self.candidates, self.photos, params, ties)), self.photos)


if __name__ == "__main__":
    unittest.main()
