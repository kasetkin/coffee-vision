"""The ML-5 review page (ticket ML-5 P6, D14, D19, D22, D23): the labelling loop's rounds, g/r points and
redraws, storage, and the blind paired mode, through Flask's test client on synthetic photos with a stand-in
redraw model. Plain unittest.

    python -m unittest tests.test_seg_review -v
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from coffeecv import seg_review
from coffeecv.backbones import MODELS_PRETRAINED
from coffeecv.config import REPO_ROOT
from coffeecv.sam_loader import L0_WEIGHTS
from coffeecv.segment_beans import BeanSegmenter, mask_sha256, named_params

from tests._tiers import real_data

H, W = 120, 160


def rect(x0, y0, x1, y1) -> np.ndarray:
    """A mask over the fractions [x0, x1) x [y0, y1) of the photo."""
    m = np.zeros((H, W), bool)
    m[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = True
    return m


class FakeDrawer:
    """The models at their boundary: a proposer that always draws the left half, and a redraw model that draws
    the bounding box of the include points, minus a cell around each exclude point."""

    propose_output = "multi3"

    def __init__(self, name):
        self.name, self.prepared, self.calls = name, [], []

    def needs(self, item):
        return item["id"] not in self.prepared

    def info(self):
        return {"model": self.name, "weights_sha256": "w" * 64, "decoder_sha256": ""}

    def propose(self, rgb):
        return rect(0, 0, 0.5, 1), 0.9

    def prepare(self, item, rgb):
        self.prepared.append(item["id"])

    def redraw(self, item, include, exclude):
        self.calls.append((item["id"], [list(p) for p in include], [list(p) for p in exclude]))
        xs, ys = [p[0] for p in include] or [0], [p[1] for p in include] or [0]
        m = rect(min(xs) - 0.1, min(ys) - 0.1, max(xs) + 0.1, max(ys) + 0.1)
        for x, y in exclude:
            m &= ~rect(x - 0.05, y - 0.05, x + 0.05, y + 0.05)
        return m, 0.8


def v(decision, reason=None):
    return {"decision": decision, "reason": reason}


def disc(x, y, r, h=H, w=W) -> np.ndarray:
    """The pixels whose centre lies within `r` of the point (x, y), fractions mapped as points are: f * (side - 1)."""
    yy, xx = np.mgrid[:h, :w]
    return (xx - x * (w - 1)) ** 2 + (yy - y * (h - 1)) ** 2 <= r * r


class PaintMask(unittest.TestCase):
    """Ticket ML-11: the owner's brush, a disc of radius r (photo pixels) along the path, set by fill and cleared
    by erase, in order. The page's tint imitates this geometry (ticket R1)."""

    def test_a_one_point_stroke_paints_a_disc(self):
        m = seg_review.paint_mask(np.zeros((H, W), bool), [{"mode": "fill", "r": 7.5, "path": [[0.25, 0.5]]}])
        self.assertTrue(np.array_equal(m, disc(0.25, 0.5, 7.5)))
        self.assertGreater(m.sum(), 150)

    def test_a_segment_paints_a_band_with_round_ends(self):
        # (20, 50) to (100, 50) in pixels of a 201 x 101 mask, r 5
        h, w = 101, 201
        m = seg_review.paint_mask(np.zeros((h, w), bool),
                                  [{"mode": "fill", "r": 5, "path": [[20 / 200, 0.5], [100 / 200, 0.5]]}])
        yy, xx = np.mgrid[:h, :w]
        band = (xx >= 20) & (xx <= 100) & (abs(yy - 50) <= 5)
        want = band | disc(20 / 200, 0.5, 5, h, w) | disc(100 / 200, 0.5, 5, h, w)
        self.assertTrue(np.array_equal(m, want))

    def test_a_path_paints_every_segment_and_an_erase_clears(self):
        path = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.8]]
        m = seg_review.paint_mask(np.ones((H, W), bool), [{"mode": "erase", "r": 3, "path": path}])
        self.assertFalse(m[round(0.2 * (H - 1)), round(0.4 * (W - 1))])          # on the first segment
        self.assertFalse(m[round(0.5 * (H - 1)), round(0.6 * (W - 1))])          # on the second
        self.assertTrue(m[round(0.5 * (H - 1)), round(0.4 * (W - 1))])           # between them
        self.assertTrue(m[round(0.2 * (H - 1)), round(0.6 * (W - 1)) + 4])       # just beyond the corner's disc

    def test_strokes_apply_in_order_and_the_mask_is_not_changed_in_place(self):
        base = np.zeros((H, W), bool)
        fill, erase = ({"mode": mode, "r": 10, "path": [[0.5, 0.5]]} for mode in ("fill", "erase"))
        self.assertFalse(seg_review.paint_mask(base, [fill, erase]).any())
        self.assertTrue(np.array_equal(seg_review.paint_mask(base, [erase, fill]), disc(0.5, 0.5, 10)))
        self.assertFalse(base.any())

    def test_a_stroke_at_the_edge_is_clipped_to_the_photo(self):
        m = seg_review.paint_mask(np.zeros((H, W), bool), [{"mode": "fill", "r": 4, "path": [[0, 0], [1, 0]]}])
        yy, _ = np.mgrid[:H, :W]
        self.assertTrue(np.array_equal(m, yy <= 4))


class Progress(unittest.TestCase):
    """Where a photo is in the loop, from its masks per round and the verdicts on them (D14: up to 3 rounds; ADR
    0030: a session's own number, 7 since 2026-10-24)."""

    def test_the_rounds(self):
        def P(masks, verdicts):
            return seg_review.progress(masks, verdicts, 3)
        self.assertEqual(P({}, {}).status, "pending")                                  # not prepared
        self.assertEqual(P({1: "m1"}, {}), ("judge", 1, None))
        self.assertEqual(P({1: "m1"}, {1: v("accept")}), ("accepted", 1, None))
        self.assertEqual(P({1: "m1"}, {1: v("decline", "beans missed")}), ("points", 1, "beans missed"))
        self.assertEqual(P({1: "m1", 2: "m2"}, {1: v("decline")}), ("judge", 2, None))
        self.assertEqual(P({1: "m1", 2: "m2"}, {1: v("decline"), 2: v("accept")}), ("accepted", 2, None))
        three = {1: "m1", 2: "m2", 3: "m3"}
        self.assertEqual(P(three, {1: v("decline"), 2: v("decline"), 3: v("accept")}), ("accepted", 3, None))
        self.assertEqual(P(three, {1: v("decline"), 2: v("decline"), 3: v("decline", "rim/tray included")}),
                         ("dropped", 3, "declined in round 3: rim/tray included"))
        self.assertEqual(P(three, {1: v("decline"), 2: v("decline"), 3: v("decline")}),
                         ("dropped", 3, "declined in round 3"))

    def test_seven_rounds_drop_only_after_the_seventh(self):
        masks = {k: f"m{k}" for k in range(1, 8)}
        declined = {k: v("decline") for k in range(1, 8)}
        self.assertEqual(seg_review.progress({k: masks[k] for k in (1, 2, 3)}, {k: declined[k] for k in (1, 2, 3)}, 7),
                         ("points", 3, None))
        self.assertEqual(seg_review.progress(masks, {**{k: declined[k] for k in range(1, 7)}, 7: v("accept")}, 7),
                         ("accepted", 7, None))
        self.assertEqual(seg_review.progress(masks, declined, 7), ("dropped", 7, "declined in round 7"))


class SessionFixture(unittest.TestCase):
    """Six synthetic photos (three training and validation positives, a training negative, two test photos), a
    session pass1 over them, prepared, and the page's helpers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.entries = []
        for k, (source, split) in enumerate([("segmenter_positive", "train"), ("pool", "validation"),
                                             ("internet_positive", "train"), ("negative", "train"),
                                             ("pool", "test"), ("negative", "test")]):
            f = root / "dataset" / source / f"p{k}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((H, W, 3), 40 * k, np.uint8)).save(f)
            self.entries.append({"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                 "source": source, "split": split, "group": str(f)})
        self.labels_dir, self.mask_root = root / "labels", root / "masks"
        # Since ML-19 P6 sessions read each entry's canonical photo (coffeecv.canonical_store, tested on its own);
        # these toy photos are read as they are, their sha256 still checked.
        def toy(path, sha256=None):
            if sha256 is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha256:
                raise ValueError(f"{path}: sha256 differs from the dataset file")
            return np.array(Image.open(path))
        self.patch = mock.patch.multiple(seg_review, load_for_record=toy, load_photo=toy)
        self.patch.start()
        self.proposer, self.redrawer = FakeDrawer("prop"), FakeDrawer("redraw")
        self.session = self.open()
        self.session.prepare(self.proposer, self.redrawer)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def open(self, proposer="prop", redraw="redraw"):
        return seg_review.LabelSession("pass1", self.entries, {"proposer": proposer, "redraw": redraw, "rounds": 3},
                                       self.labels_dir, self.mask_root)

    def client(self):
        return seg_review.create_label_app(self.open(), self.redrawer, "Accept the mask only if <rule>.").test_client()

    def post(self, c, url, body, code=200):
        r = c.post(url, json=body)
        self.assertEqual(r.status_code, code, r.get_data(as_text=True))
        return r.get_json()

    def info(self, c, i):
        page = c.get(f"/item/{i}").get_data(as_text=True)
        return json.loads(page.split("const info = ", 1)[1].split(";\n", 1)[0])

    def verdict_rows(self):
        return [json.loads(line) for line in (self.labels_dir / "pass1.verdicts.jsonl").read_text().splitlines()]


class LabelSession(SessionFixture):
    def test_only_training_and_validation_positives_are_shown_negatives_get_empty_labels(self):
        c = self.client()
        self.assertEqual(self.info(c, 0)["n"], 3)
        self.assertEqual(c.get("/item/3").status_code, 404)
        self.assertEqual(self.redrawer.prepared, ["segmenter_positive__p0", "pool__p1", "internet_positive__p2"])
        neg = np.array(Image.open(self.mask_root / "pass1" / "neg" / "negative__p3.png"))
        self.assertEqual((neg.shape, int(neg.sum())), ((H, W), 0))
        self.assertFalse((self.mask_root / "pass1" / "neg" / "negative__p5.png").exists())   # test split
        rows = {r["id"]: r for r in self.session.labels()}
        self.assertEqual(rows["negative__p3"]["status"], "negative")
        self.assertNotIn("pool__p4", rows)

    def test_a_negative_whose_empty_label_was_never_prepared_is_pending(self):
        # ML-40: `status` on pass17 after ML-38's intake wrote two new negatives as `negative`, with a mask path
        # to a file `prepare` had never written; a reader of the labels then failed on the missing file
        (self.mask_root / "pass1" / "neg" / "negative__p3.png").unlink()   # as a negative added after prepare
        row = {r["id"]: r for r in self.session.labels()}["negative__p3"]
        self.assertEqual((row["status"], row["mask"], row["mask_sha256"]), ("pending", "", ""))
        rep = seg_review.report(self.session.labels(), rounds=3)
        self.assertEqual((rep["photos"], rep["negatives"], rep["negatives_pending"]), (3, 1, 1))
        self.assertNotIn("negative", rep["by_source"])
        self.session.prepare(self.proposer, self.redrawer)   # a resume of `label` writes it
        row = {r["id"]: r for r in self.session.labels()}["negative__p3"]
        self.assertEqual(row["status"], "negative")
        self.assertTrue(row["mask_sha256"])

    def test_round_1_shows_the_proposal_and_an_accept_makes_it_the_label(self):
        c = self.client()
        info = self.info(c, 0)
        self.assertEqual((info["status"], info["round"], info["model"]), ("judge", 1, "prop"))
        r = self.post(c, "/decide/0", {"decision": "accept"})
        self.assertEqual((r["status"], r["round"], r["next"]), ("accepted", 1, 1))
        row = self.verdict_rows()[-1]
        self.assertEqual({k: row[k] for k in ("item", "round", "decision", "include", "exclude", "model")},
                         {"item": "segmenter_positive__p0", "round": 1, "decision": "accept", "include": [],
                          "exclude": [], "model": "prop"})
        self.assertEqual(row["mask_sha256"], mask_sha256(rect(0, 0, 0.5, 1)))
        label = {r["id"]: r for r in self.session.labels()}["segmenter_positive__p0"]
        self.assertEqual((label["status"], label["round"]), ("accepted", 1))
        self.assertTrue(np.array_equal(np.array(Image.open(Path(label["mask"]))) > 0, rect(0, 0, 0.5, 1)))

    def test_decline_points_redraw_and_judge_again(self):
        c = self.client()
        r = self.post(c, "/decide/1", {"decision": "decline", "reason": "beans missed"})
        self.assertEqual((r["status"], r["round"]), ("points", 1))
        r = self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": []})
        self.assertEqual((r["status"], r["round"]), ("judge", 2))
        # not judged yet: another point and Enter replace round 2's mask
        r = self.post(c, "/redraw/1", {"include": [[0.5, 0.5], [0.8, 0.8]], "exclude": [[0.6, 0.6]]})
        self.assertEqual((r["status"], r["round"]), ("judge", 2))
        self.assertEqual(self.redrawer.calls[-1], ("pool__p1", [[0.5, 0.5], [0.8, 0.8]], [[0.6, 0.6]]))
        info = self.info(c, 1)
        self.assertEqual((info["model"], info["points"]), ("redraw", {"include": [[0.5, 0.5], [0.8, 0.8]],
                                                                       "exclude": [[0.6, 0.6]]}))
        r = self.post(c, "/decide/1", {"decision": "accept"})
        self.assertEqual((r["status"], r["round"]), ("accepted", 2))
        row = self.verdict_rows()[-1]
        want = rect(0.5 - 0.1, 0.5 - 0.1, 0.8 + 0.1, 0.8 + 0.1) & ~rect(0.6 - 0.05, 0.6 - 0.05, 0.6 + 0.05, 0.6 + 0.05)
        self.assertEqual((row["round"], row["mask_sha256"], row["include"], row["exclude"], row["output"]),
                         (2, mask_sha256(want), [[0.5, 0.5], [0.8, 0.8]], [[0.6, 0.6]], "multi3"))
        index = list(csv.DictReader((self.mask_root / "pass1" / "r2" / "index.csv").read_text().splitlines()))
        self.assertEqual([(x["id"], x["mask_sha256"]) for x in index], [("pool__p1", mask_sha256(want))])
        self.assertEqual(self.info(self.client(), 1)["status"], "accepted")       # a new server reads it back

    def test_still_declined_in_round_3_is_dropped_with_its_reason(self):
        c = self.client()
        self.post(c, "/decide/2", {"decision": "decline"})
        self.post(c, "/redraw/2", {"include": [[0.3, 0.3]], "exclude": []})
        self.post(c, "/decide/2", {"decision": "decline"})
        self.assertEqual(self.info(c, 2)["points"], {"include": [[0.3, 0.3]], "exclude": []})   # points so far
        self.post(c, "/redraw/2", {"include": [[0.3, 0.3]], "exclude": [[0.9, 0.9]]})
        r = self.post(c, "/decide/2", {"decision": "decline", "reason": "rim/tray included"})
        self.assertEqual((r["status"], r["round"]), ("dropped", 3))
        self.post(c, "/redraw/2", {"include": [[0.5, 0.5]], "exclude": []}, 409)
        label = {r["id"]: r for r in self.session.labels()}["internet_positive__p2"]
        self.assertEqual((label["status"], label["reason"], label["mask"]),
                         ("dropped", "declined in round 3: rim/tray included", ""))

    def test_bad_redraws_and_verdicts_are_refused(self):
        c = self.client()
        self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": []}, 409)       # round 1 not declined
        self.post(c, "/decide/0", {"decision": "maybe"}, 400)
        self.post(c, "/decide/0", {"decision": "decline", "reason": "made up"}, 400)
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [], "exclude": []}, 400)                  # no point
        self.post(c, "/redraw/0", {"include": [[1.5, 0.5]], "exclude": []}, 400)        # off the photo
        self.post(c, "/redraw/9", {"include": [[0.5, 0.5]], "exclude": []}, 404)
        self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": []})
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": []}, 400)        # nothing new
        self.assertEqual(len(self.redrawer.calls), 1)

    def fenced(self, mask, fence):
        """`mask` cut to `fence`, whose corners map to pixels as points do: f * (side - 1), rounded."""
        x0, y0, x1, y1 = fence
        keep = np.zeros_like(mask)
        keep[round(y0 * (H - 1)):round(y1 * (H - 1)) + 1, round(x0 * (W - 1)):round(x1 * (W - 1)) + 1] = True
        return mask & keep

    def test_a_fence_cuts_the_redraw_to_its_rectangle_and_is_recorded(self):
        # Ticket ML-9 P1: XL0-v3 ignores a box smaller than the photo, so the owner's rectangle bounds the mask.
        c = self.client()
        self.post(c, "/decide/1", {"decision": "decline", "reason": "rim/tray included"})
        fence = [0.45, 0.45, 0.55, 0.55]
        r = self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": [], "fence": fence})
        self.assertEqual((r["status"], r["round"]), ("judge", 2))
        self.assertEqual(self.redrawer.calls[-1], ("pool__p1", [[0.5, 0.5]], []))     # the model sees no fence
        want = self.fenced(rect(0.4, 0.4, 0.6, 0.6), fence)
        info = self.info(c, 1)
        self.assertEqual((info["mask_sha256"], info["fence"]), (mask_sha256(want), fence))
        self.assertEqual(info["points"], {"include": [[0.5, 0.5]], "exclude": []})
        self.post(c, "/decide/1", {"decision": "accept"})
        self.assertEqual((self.verdict_rows()[-1]["fence"], self.verdict_rows()[-1]["mask_sha256"]),
                         (fence, mask_sha256(want)))
        index = list(csv.DictReader((self.mask_root / "pass1" / "r2" / "index.csv").read_text().splitlines()))
        self.assertEqual(json.loads(index[0]["fence"]), fence)
        self.session.write_labels()
        label = {r["id"]: r for r in seg_review.accepted_labels("pass1", self.mask_root)}["pool__p1"]
        self.assertEqual((label["fence"], label["include"]), (fence, [[0.5, 0.5]]))

    def test_a_fence_alone_redraws_and_a_new_fence_is_a_new_prompt(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "fence": [0.0, 0.0, 0.05, 0.05]})
        self.assertEqual(self.info(c, 0)["round"], 2)
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "fence": [0.0, 0.0, 0.05, 0.05]}, 400)   # nothing new
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "fence": [0.0, 0.0, 0.08, 0.08]})
        self.assertEqual((self.info(c, 0)["round"], self.info(c, 0)["fence"]), (3, [0.0, 0.0, 0.08, 0.08]))

    def test_bad_fences_are_refused(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "decline"})
        for fence in ([0.6, 0.4, 0.4, 0.7], [0.1, 0.1, 1.2, 0.9], [0.1, 0.1, 0.9], "all", [0.3, 0.3, 0.3, 0.6]):
            self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": [], "fence": fence}, 400)
        self.assertEqual(self.redrawer.calls, [])

    def test_rows_from_before_the_fence_read_as_none(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "accept"})
        self.assertIsNone(self.info(c, 0)["fence"])
        self.assertIsNone(self.verdict_rows()[-1]["fence"])
        self.session.write_labels()
        f = self.mask_root / "pass1" / "labels.csv"
        rows = list(csv.DictReader(f.read_text().splitlines()))
        with open(f, "w", newline="") as out:                       # a labels.csv written before the column
            wr = csv.DictWriter(out, fieldnames=[k for k in rows[0] if k != "fence"], extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        self.assertIsNone(seg_review.accepted_labels("pass1", self.mask_root)[0]["fence"])

    def test_strokes_paint_the_redraw_after_the_fence_and_are_recorded(self):
        # Ticket ML-11: drawn, fenced, then painted; a fill outside the fence stays.
        c = self.client()
        self.post(c, "/decide/1", {"decision": "decline", "reason": "beans missed"})
        fence = [0.3, 0.3, 0.7, 0.7]
        strokes = [{"mode": "fill", "r": 6.0, "path": [[0.1, 0.1]]},
                   {"mode": "erase", "r": 3.0, "path": [[0.45, 0.5], [0.55, 0.5]]}]
        r = self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": [], "fence": fence, "strokes": strokes})
        self.assertEqual((r["status"], r["round"]), ("judge", 2))
        self.assertEqual(self.redrawer.calls[-1], ("pool__p1", [[0.5, 0.5]], []))     # the model sees no stroke
        want = seg_review.paint_mask(self.fenced(rect(0.4, 0.4, 0.6, 0.6), fence), strokes)
        self.assertTrue(want[round(0.1 * (H - 1)), round(0.1 * (W - 1))])          # filled outside the fence
        self.assertFalse(want[round(0.5 * (H - 1)), round(0.5 * (W - 1))])         # erased inside
        info = self.info(c, 1)
        self.assertEqual((info["mask_sha256"], info["strokes"]), (mask_sha256(want), strokes))
        self.assertEqual((info["width"], info["height"]), (W, H))
        self.assertTrue(np.array_equal(np.array(Image.open(self.mask_root / "pass1" / "r2" / "pool__p1.png")) > 0,
                                       want))
        self.post(c, "/decide/1", {"decision": "accept"})
        self.assertEqual(self.verdict_rows()[-1]["strokes"], strokes)
        index = list(csv.DictReader((self.mask_root / "pass1" / "r2" / "index.csv").read_text().splitlines()))
        self.assertEqual(json.loads(index[0]["strokes"]), strokes)
        self.session.write_labels()
        label = {r["id"]: r for r in seg_review.accepted_labels("pass1", self.mask_root)}["pool__p1"]
        self.assertEqual((label["strokes"], label["fence"]), (strokes, fence))

    def test_strokes_alone_redraw_and_carry_to_later_rounds(self):
        # Ticket ML-11 D3, D4: a strokes-only Enter reruns the model on the points, and every stroke so far applies.
        c = self.client()
        self.post(c, "/decide/0", {"decision": "decline"})
        first = {"mode": "erase", "r": 5, "path": [[0.2, 0.5]]}
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "strokes": [first]})
        self.assertEqual((self.info(c, 0)["round"], self.redrawer.calls[-1]), (2, ("segmenter_positive__p0", [], [])))
        self.assertEqual(self.info(c, 0)["strokes"], [{**first, "r": 5.0}])
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "strokes": [first]}, 400)        # nothing new
        self.assertEqual(len(self.redrawer.calls), 1)
        second = {"mode": "fill", "r": 4, "path": [[0.8, 0.5], [0.9, 0.5]]}
        self.post(c, "/redraw/0", {"include": [[0.3, 0.3]], "exclude": [], "strokes": [first, second]})
        info = self.info(c, 0)
        self.assertEqual((info["round"], [s["mode"] for s in info["strokes"]]), (3, ["erase", "fill"]))
        model = self.redrawer.redraw({"id": "x"}, [[0.3, 0.3]], [])[0]
        self.assertEqual(info["mask_sha256"], mask_sha256(seg_review.paint_mask(model, [first, second])))
        # a carried stroke undone (U, ticket D9) is a new prompt too; round 3, not judged yet, is replaced
        self.post(c, "/redraw/0", {"include": [[0.3, 0.3]], "exclude": [], "strokes": [second]})
        self.assertEqual(self.info(c, 0)["mask_sha256"], mask_sha256(seg_review.paint_mask(model, [second])))

    def test_bad_strokes_are_refused(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "decline"})
        good = {"mode": "fill", "r": 3, "path": [[0.5, 0.5]]}
        for bad in ("all", [{**good, "mode": "paint"}], [{**good, "r": 0}], [{**good, "r": -2}], [{**good, "r": True}],
                    [{**good, "r": max(H, W) + 1}], [{**good, "path": []}], [{**good, "path": [[0.5, 1.2]]}],
                    [{**good, "path": [[0.5]]}], [{**good, "path": [0.5, 0.5]}], [{"mode": "fill", "r": 3}],
                    [{**good, "colour": "red"}], ["fill"]):
            with self.subTest(strokes=bad):
                self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": [], "strokes": bad}, 400)
        self.assertEqual(self.redrawer.calls, [])
        self.post(c, "/redraw/0", {"include": [], "exclude": [], "strokes": [{**good, "r": max(H, W)}]})

    def test_rows_from_before_the_strokes_read_as_none(self):
        # Sessions pass3-pass7 are DVC-tracked and are not rewritten: a missing column is no stroke.
        c = self.client()
        self.post(c, "/decide/0", {"decision": "decline"})
        self.post(c, "/redraw/0", {"include": [[0.5, 0.5]], "exclude": []})
        self.post(c, "/decide/0", {"decision": "accept"})
        self.assertEqual((self.info(c, 0)["strokes"], self.verdict_rows()[-1]["strokes"]), ([], []))
        for f in (self.mask_root / "pass1" / "r1" / "index.csv", self.mask_root / "pass1" / "r2" / "index.csv"):
            rows = list(csv.DictReader(f.read_text().splitlines()))
            with open(f, "w", newline="") as out:                   # an index.csv written before the column
                wr = csv.DictWriter(out, fieldnames=[k for k in rows[0] if k != "strokes"], extrasaction="ignore")
                wr.writeheader()
                wr.writerows(rows)
        session = self.open()
        self.assertEqual(session.state(session.items[0]), ("accepted", 2, None))
        self.assertEqual((session.strokes(session.items[0], 2), self.info(self.client(), 0)["strokes"]), ([], []))
        session.write_labels()
        f = self.mask_root / "pass1" / "labels.csv"
        rows = list(csv.DictReader(f.read_text().splitlines()))
        with open(f, "w", newline="") as out:                       # a labels.csv written before the column
            wr = csv.DictWriter(out, fieldnames=[k for k in rows[0] if k != "strokes"], extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        self.assertEqual(seg_review.accepted_labels("pass1", self.mask_root)[0]["strokes"], [])

    def test_a_recheck_keeps_a_painted_labels_strokes(self):
        # Plan finding 4: recheck_in copies the index row whole, so the strokes come with the points and fence.
        c = self.client()
        self.post(c, "/decide/1", {"decision": "decline"})
        strokes = [{"mode": "erase", "r": 4.0, "path": [[0.5, 0.5], [0.55, 0.55]]}]
        self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": [], "strokes": strokes})
        self.post(c, "/decide/1", {"decision": "accept"})
        painted = self.info(c, 1)["mask_sha256"]
        again = seg_review.LabelSession("pass2", self.entries, {"proposer": "prop", "redraw": "redraw",
                                                                "recheck": "pass1", "rounds": 3},
                                        self.labels_dir, self.mask_root)
        again.prepare(self.proposer, self.redrawer)
        info = self.info(seg_review.create_label_app(again, self.redrawer, "rule").test_client(), 1)
        self.assertEqual((info["item"], info["round"], info["mask_sha256"], info["strokes"], info["points"]),
                         ("pool__p1", 1, painted, strokes, {"include": [[0.5, 0.5]], "exclude": []}))

    def test_home_goes_to_the_first_photo_left_to_do_and_images_render(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "accept"})
        self.assertEqual(c.get("/").headers["Location"], "/item/1")
        page = c.get("/item/0").get_data(as_text=True)
        self.assertIn("Accept the mask only if &lt;rule&gt;.", page)
        for url in ("/img/0/view.jpg", "/img/0/view.jpg?outline=0", "/img/0/zoom.jpg?x=0.5&y=0.5"):
            r = c.get(url)
            self.assertEqual((r.status_code, r.mimetype), (200, "image/jpeg"), url)

    def test_status_writes_labels_and_reports_by_round_and_source(self):
        c = self.client()
        self.post(c, "/decide/0", {"decision": "accept"})
        self.post(c, "/decide/1", {"decision": "decline"})
        self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": []})
        self.post(c, "/decide/1", {"decision": "accept"})
        rows = self.session.write_labels()
        on_disk = list(csv.DictReader((self.mask_root / "pass1" / "labels.csv").read_text().splitlines()))
        self.assertEqual([r["status"] for r in on_disk], ["accepted", "accepted", "pending", "negative"])
        rep = seg_review.report(rows, rounds=3)
        self.assertEqual(rep["by_source"], {"internet_positive": {"pending": 1}, "pool": {"accepted_r2": 1},
                                            "segmenter_positive": {"accepted_r1": 1}})
        self.assertEqual((rep["accepted_by_round"], rep["negatives"]), ({"r1": 1, "r2": 1, "r3": 0}, 1))
        self.assertEqual([(r["path"], r["round"], r["include"]) for r in seg_review.accepted_labels(
            "pass1", self.mask_root)], [(self.entries[0]["path"], 1, []), (self.entries[1]["path"], 2, [[0.5, 0.5]])])

    def test_a_resume_with_other_models_is_refused(self):
        with self.assertRaisesRegex(ValueError, "redraw"):
            self.open(redraw="pretrained_xl0")

    def test_a_session_file_from_before_carry_resumes_without_one(self):
        meta = self.labels_dir / "pass1.session.json"
        old = {k: v for k, v in json.loads(meta.read_text()).items() if k != "carry"}   # as pass1 and pass2 are
        meta.write_text(json.dumps(old))
        self.assertIsNone(self.open().carry)
        self.assertIsNone(seg_review.LabelSession("pass1", self.entries, None, self.labels_dir, self.mask_root).carry)

    def test_a_session_file_from_before_rounds_resumes_with_three(self):
        meta = self.labels_dir / "pass1.session.json"
        old = {k: v for k, v in json.loads(meta.read_text()).items() if k != "rounds"}  # as pass1-pass4 are
        meta.write_text(json.dumps(old))
        resumed = seg_review.LabelSession("pass1", self.entries, {"proposer": "prop", "redraw": "redraw"},
                                          self.labels_dir, self.mask_root)
        self.assertEqual(resumed.rounds, 3)
        self.assertEqual(seg_review.LabelSession("pass1", self.entries, None, self.labels_dir, self.mask_root).rounds, 3)

    def test_a_new_session_gets_seven_rounds_and_keeps_them(self):
        new = seg_review.LabelSession("pass9", self.entries, {"proposer": "prop", "redraw": "redraw"},
                                      self.labels_dir, self.mask_root)
        self.assertEqual(new.rounds, seg_review.ROUNDS_DEFAULT)
        self.assertEqual(seg_review.ROUNDS_DEFAULT, 7)
        self.assertEqual(json.loads((self.labels_dir / "pass9.session.json").read_text())["rounds"], 7)
        self.assertEqual(seg_review.LabelSession("pass9", self.entries, None, self.labels_dir, self.mask_root).rounds, 7)
        with self.assertRaisesRegex(ValueError, "rounds"):
            seg_review.LabelSession("pass9", self.entries, {"proposer": "prop", "redraw": "redraw", "rounds": 3},
                                    self.labels_dir, self.mask_root)
        self.assertEqual(self.info(seg_review.create_label_app(new, self.redrawer, "rule").test_client(), 0)["rounds"], 7)


class CarriedSession(SessionFixture):
    """Ticket ML-6 D3 (a), plan P3: a session that starts from an earlier one. pass1 accepts p0 in round 1 and p1
    in round 2 and drops p2; pass2 carries pass1 and adds a new photo, p6."""

    def setUp(self):
        super().setUp()
        c = self.client()
        self.post(c, "/decide/0", {"decision": "accept"})
        self.post(c, "/decide/1", {"decision": "decline"})
        self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": []})
        self.post(c, "/decide/1", {"decision": "accept"})
        for k in range(3):
            self.post(c, "/decide/2", {"decision": "decline", "reason": "beans missed"})
            if k < 2:
                self.post(c, "/redraw/2", {"include": [[0.3, 0.3 + 0.1 * k]], "exclude": []})
        self.pass1_labels = {r["id"]: r for r in self.session.write_labels()}
        f = Path(self.tmp.name) / "dataset" / "segmenter_positive" / "p6.png"
        Image.fromarray(np.full((H, W, 3), 250, np.uint8)).save(f)
        self.entries.append({"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                             "source": "segmenter_positive", "split": "train", "group": str(f)})
        self.proposer2, self.redrawer2 = FakeDrawer("prop2"), FakeDrawer("redraw2")
        self.carried = self.open_pass2()
        self.carried.prepare(self.proposer2, self.redrawer2)

    def open_pass2(self, carry="pass1"):
        return seg_review.LabelSession("pass2", self.entries, {"proposer": "prop2", "redraw": "redraw2",
                                                               "carry": carry, "rounds": 3},
                                       self.labels_dir, self.mask_root)

    def test_an_accepted_photo_keeps_its_round_and_mask_marked_carried(self):
        for i, k in (("segmenter_positive__p0", 1), ("pool__p1", 2)):
            item = next(it for it in self.carried.items if it["id"] == i)
            self.assertEqual(self.carried.state(item), ("accepted", k, None))
            self.assertEqual(self.carried.row(item, k)["mask_sha256"], self.pass1_labels[i]["mask_sha256"])
        rows = [json.loads(x) for x in (self.labels_dir / "pass2.verdicts.jsonl").read_text().splitlines()]
        self.assertEqual({(r["item"], r["round"], r["decision"], r["carried_from"]) for r in rows},
                         {("segmenter_positive__p0", 1, "accept", "pass1"), ("pool__p1", 1, "decline", "pass1"),
                          ("pool__p1", 2, "accept", "pass1")})

    def test_the_page_shows_the_earlier_drop_and_the_new_photo_with_the_new_proposal(self):
        c = seg_review.create_label_app(self.open_pass2(), self.redrawer2, "rule").test_client()
        shown = [self.info(c, i) for i in range(2)]
        self.assertEqual([(s["item"], s["status"], s["round"], s["model"]) for s in shown],
                         [("internet_positive__p2", "judge", 1, "prop2"), ("segmenter_positive__p6", "judge", 1, "prop2")])
        self.assertEqual(shown[0]["n"], 2)
        self.assertEqual(c.get("/item/2").status_code, 404)
        self.assertEqual(self.redrawer2.prepared, ["internet_positive__p2", "segmenter_positive__p6"])

    def test_labels_of_the_carried_photos_equal_the_earlier_sessions_but_for_where_the_mask_is(self):
        rows = {r["id"]: r for r in self.carried.write_labels()}
        for i in ("segmenter_positive__p0", "pool__p1"):
            mine, theirs = rows[i], self.pass1_labels[i]
            self.assertEqual({k: v for k, v in mine.items() if k != "mask"},
                             {k: v for k, v in theirs.items() if k != "mask"})
            self.assertIn("/pass2/", mine["mask"])
            self.assertEqual(Path(mine["mask"]).read_bytes(), Path(theirs["mask"]).read_bytes())
        self.assertEqual((rows["internet_positive__p2"]["status"], rows["segmenter_positive__p6"]["status"]),
                         ("pending", "pending"))

    def test_a_second_prepare_carries_nothing_twice(self):
        before = (self.labels_dir / "pass2.verdicts.jsonl").read_text()
        self.open_pass2().prepare(self.proposer2, self.redrawer2)
        self.assertEqual((self.labels_dir / "pass2.verdicts.jsonl").read_text(), before)

    def test_the_session_file_records_the_carry_and_a_resume_with_another_is_refused(self):
        meta = json.loads((self.labels_dir / "pass2.session.json").read_text())
        self.assertEqual(meta["carry"], "pass1")
        for other in (None, "pass0"):
            with self.subTest(carry=other), self.assertRaisesRegex(ValueError, "carry"):
                self.open_pass2(carry=other)
        resumed = seg_review.LabelSession("pass2", self.entries, None, self.labels_dir, self.mask_root)
        self.assertEqual(resumed.carry, "pass1")

    def renamed_entries(self, old="pool/p1.png", new="pool/p1_renamed.png"):
        """self.entries with the photo at `old` (under dataset/) moved to `new`, bytes unchanged, as the owner
        renames photos."""
        root = Path(self.tmp.name) / "dataset"
        (root / new).write_bytes((root / old).read_bytes())
        return [{**e, "path": str(root / new), "group": str(root / new)} if e["path"] == str(root / old) else e
                for e in self.entries]

    def open_session(self, name, entries, **models):
        return seg_review.LabelSession(name, entries, {"proposer": "prop2", "redraw": "redraw2", "rounds": 3, **models},
                                       self.labels_dir, self.mask_root)

    def test_a_renamed_photo_carries_its_label_by_its_sha256(self):
        moved = self.open_session("pass5", self.renamed_entries(), carry="pass1")
        moved.prepare(self.proposer2, self.redrawer2)
        item = next(it for it in moved.items if it["id"] == "pool__p1_renamed")
        self.assertEqual(moved.state(item), ("accepted", 2, None))
        self.assertEqual(moved.row(item, 2)["mask_sha256"], self.pass1_labels["pool__p1"]["mask_sha256"])
        self.assertEqual(moved.row(item, 2)["path"], item["path"])
        rows = [json.loads(x) for x in (self.labels_dir / "pass5.verdicts.jsonl").read_text().splitlines()]
        self.assertEqual({(r["round"], r["path"], r.get("carried_from_path")) for r in rows if r["item"] == item["id"]},
                         {(1, item["path"], self.entries[1]["path"]), (2, item["path"], self.entries[1]["path"])})
        self.assertNotIn("pool__p1_renamed", self.redrawer2.prepared)
        self.assertNotIn("carried_from_path", next(r for r in rows if r["item"] == "segmenter_positive__p0"))

    def test_a_copy_of_a_photo_still_in_the_data_carries_nothing(self):
        root = Path(self.tmp.name) / "dataset"
        (root / "pool" / "p0_copy.png").write_bytes((root / "segmenter_positive" / "p0.png").read_bytes())
        entries = self.entries + [{**self.entries[0], "path": str(root / "pool" / "p0_copy.png"), "source": "pool"}]
        copied = self.open_session("pass5", entries, carry="pass1")
        copied.prepare(self.proposer2, self.redrawer2)
        self.assertEqual(copied.carried(), {"segmenter_positive__p0", "pool__p1"})

    def test_the_report_counts_carried_and_new_labels_apart(self):
        c = seg_review.create_label_app(self.open_pass2(), self.redrawer2, "rule").test_client()
        self.post(c, "/decide/1", {"decision": "accept"})                  # the new photo, p6
        rep = seg_review.report(self.carried.write_labels(), self.carried.carried(), rounds=3)
        self.assertEqual(rep["by_source"], {"internet_positive": {"pending": 1}, "pool": {"carried_r2": 1},
                                            "segmenter_positive": {"accepted_r1": 1, "carried_r1": 1}})
        self.assertEqual((rep["carried"], rep["accepted_by_round"]), (2, {"r1": 1, "r2": 0, "r3": 0}))


class RecheckedSession(CarriedSession):
    """The owner's re-review of every label (2026-10-25): pass3 rechecks pass1. As in CarriedSession, pass1
    accepted p0 in round 1 and p1 in round 2 and dropped p2, and p6 is new. pass3 shows every positive: p0 and p1
    with their pass1 label as the round-1 mask to judge, p2 and p6 with the proposer's."""

    def setUp(self):
        super().setUp()
        self.proposer3, self.redrawer3 = FakeDrawer("prop3"), FakeDrawer("redraw3")
        self.rechecked = self.open_pass3()
        self.rechecked.prepare(self.proposer3, self.redrawer3)

    def open_pass3(self, recheck="pass1", carry=None):
        return seg_review.LabelSession("pass3", self.entries, {"proposer": "prop3", "redraw": "redraw3",
                                                               "carry": carry, "recheck": recheck, "rounds": 3},
                                       self.labels_dir, self.mask_root)

    def item(self, i):
        return next(it for it in self.rechecked.items if it["id"] == i)

    def test_every_positive_is_shown_an_earlier_label_as_its_round_1_mask(self):
        c = seg_review.create_label_app(self.open_pass3(), self.redrawer3, "rule").test_client()
        shown = [self.info(c, i) for i in range(4)]
        self.assertEqual([(s["item"], s["status"], s["round"], s["model"]) for s in shown],
                         [("segmenter_positive__p0", "judge", 1, "prop"), ("pool__p1", "judge", 1, "redraw"),
                          ("internet_positive__p2", "judge", 1, "prop3"), ("segmenter_positive__p6", "judge", 1, "prop3")])
        for i in ("segmenter_positive__p0", "pool__p1"):
            self.assertEqual(self.rechecked.row(self.item(i), 1)["mask_sha256"], self.pass1_labels[i]["mask_sha256"])
        self.assertEqual(shown[1]["points"], {"include": [[0.5, 0.5]], "exclude": []})     # what drew p1's label
        self.assertEqual(self.rechecked.carried(), set())
        self.assertFalse((self.labels_dir / "pass3.verdicts.jsonl").exists())               # nothing judged yet
        self.assertEqual(sorted(self.redrawer3.prepared), sorted(it["id"] for it in self.rechecked.items))

    def test_an_accepted_recheck_keeps_the_earlier_label(self):
        c = seg_review.create_label_app(self.open_pass3(), self.redrawer3, "rule").test_client()
        self.post(c, "/decide/1", {"decision": "accept"})
        row = {r["id"]: r for r in self.rechecked.write_labels()}["pool__p1"]
        self.assertEqual((row["status"], row["round"], row["mask_sha256"], row["include"]),
                         ("accepted", 1, self.pass1_labels["pool__p1"]["mask_sha256"], "[[0.5, 0.5]]"))

    def test_a_declined_recheck_redraws_from_its_earlier_points_plus_new_ones(self):
        c = seg_review.create_label_app(self.open_pass3(), self.redrawer3, "rule").test_client()
        self.post(c, "/decide/1", {"decision": "decline", "reason": "beans missed"})
        self.post(c, "/redraw/1", {"include": [[0.5, 0.5]], "exclude": []}, code=400)      # no new point
        self.post(c, "/redraw/1", {"include": [[0.5, 0.5], [0.2, 0.2]], "exclude": []})
        self.assertEqual(self.redrawer3.calls, [("pool__p1", [[0.5, 0.5], [0.2, 0.2]], [])])
        self.assertEqual(self.rechecked.state(self.item("pool__p1")), ("judge", 2, None))

    def test_a_renamed_photo_is_rechecked_from_its_earlier_label(self):
        moved = self.open_session("pass6", self.renamed_entries(), recheck="pass1")
        moved.prepare(self.proposer3, self.redrawer3)
        item = next(it for it in moved.items if it["id"] == "pool__p1_renamed")
        self.assertEqual(moved.row(item, 1)["mask_sha256"], self.pass1_labels["pool__p1"]["mask_sha256"])
        self.assertEqual((moved.row(item, 1)["id"], moved.row(item, 1)["path"]), (item["id"], item["path"]))
        self.assertEqual(moved.points(item, 1), {"include": [[0.5, 0.5]], "exclude": []})

    def test_a_second_prepare_changes_nothing(self):
        index = (self.mask_root / "pass3" / "r1" / "index.csv").read_text()
        self.open_pass3().prepare(self.proposer3, self.redrawer3)
        self.assertEqual((self.mask_root / "pass3" / "r1" / "index.csv").read_text(), index)

    def test_the_session_file_records_the_recheck_and_a_resume_with_another_is_refused(self):
        self.assertEqual(json.loads((self.labels_dir / "pass3.session.json").read_text())["recheck"], "pass1")
        for other in (None, "pass2"):
            with self.subTest(recheck=other), self.assertRaisesRegex(ValueError, "recheck"):
                self.open_pass3(recheck=other)
        self.assertEqual(seg_review.LabelSession("pass3", self.entries, None, self.labels_dir, self.mask_root).recheck,
                         "pass1")

    def test_a_session_carries_or_rechecks_not_both(self):
        with self.assertRaisesRegex(ValueError, "carries or rechecks"):
            seg_review.LabelSession("pass4", self.entries, {"proposer": "p", "redraw": "r", "carry": "pass1",
                                                            "recheck": "pass2"}, self.labels_dir, self.mask_root)
        with self.assertRaisesRegex(ValueError, "itself"):
            seg_review.LabelSession("pass4", self.entries, {"proposer": "p", "redraw": "r", "recheck": "pass4"},
                                    self.labels_dir, self.mask_root)

    def test_a_session_file_from_before_recheck_resumes_without_one(self):
        meta = self.labels_dir / "pass2.session.json"
        meta.write_text(json.dumps({k: v for k, v in json.loads(meta.read_text()).items() if k != "recheck"}))
        self.assertIsNone(self.open_pass2().recheck)


class RecheckedSinceSession(CarriedSession):
    """The owner's review of every photo new since a segmenter's training session (ML-19, 2026-11-04): pass4
    rechecks pass1 since pass9. pass9, the session the segmenter trained on, accepted p0 only; pass1 accepted p0 and
    p1 and dropped p2; p6 is new. pass4 keeps p0 as carried, unshown, and shows p1 from its pass1 label and p2 and
    p6 from the proposer's."""

    def setUp(self):
        super().setUp()
        trained = seg_review.LabelSession("pass9", self.entries, {"proposer": "prop", "redraw": "redraw", "rounds": 3},
                                          self.labels_dir, self.mask_root)
        trained.prepare(self.proposer, self.redrawer)
        c = seg_review.create_label_app(trained, self.redrawer, "rule").test_client()
        self.post(c, "/decide/0", {"decision": "accept"})                  # p0 only
        trained.write_labels()
        self.proposer4, self.redrawer4 = FakeDrawer("prop4"), FakeDrawer("redraw4")
        self.since = self.open_pass4()
        self.since.prepare(self.proposer4, self.redrawer4)

    def open_pass4(self, since="pass9", recheck="pass1", entries=None, name="pass4"):
        return seg_review.LabelSession(name, entries or self.entries,
                                       {"proposer": "prop4", "redraw": "redraw4", "recheck": recheck,
                                        "since": since, "rounds": 3}, self.labels_dir, self.mask_root)

    def test_the_photos_the_since_session_accepted_are_carried_and_the_rest_shown(self):
        self.assertEqual(self.since.carried(), {"segmenter_positive__p0"})
        c = seg_review.create_label_app(self.open_pass4(), self.redrawer4, "rule").test_client()
        shown = [self.info(c, i) for i in range(3)]
        self.assertEqual([(s["item"], s["status"], s["round"], s["model"]) for s in shown],
                         [("pool__p1", "judge", 1, "redraw"), ("internet_positive__p2", "judge", 1, "prop4"),
                          ("segmenter_positive__p6", "judge", 1, "prop4")])
        self.assertEqual(c.get("/item/3").status_code, 404)
        p1 = next(it for it in self.since.items if it["id"] == "pool__p1")
        self.assertEqual(self.since.row(p1, 1)["mask_sha256"], self.pass1_labels["pool__p1"]["mask_sha256"])
        self.assertEqual(shown[0]["points"], {"include": [[0.5, 0.5]], "exclude": []})     # what drew p1's label
        self.assertEqual(sorted(self.redrawer4.prepared), ["internet_positive__p2", "pool__p1", "segmenter_positive__p6"])

    def test_the_carried_label_equals_the_rechecked_sessions(self):
        row = {r["id"]: r for r in self.since.write_labels()}["segmenter_positive__p0"]
        self.assertEqual({k: v for k, v in row.items() if k != "mask"},
                         {k: v for k, v in self.pass1_labels["segmenter_positive__p0"].items() if k != "mask"})
        verdicts = [json.loads(x) for x in (self.labels_dir / "pass4.verdicts.jsonl").read_text().splitlines()]
        self.assertEqual({(r["item"], r["carried_from"]) for r in verdicts}, {("segmenter_positive__p0", "pass1")})

    def test_a_photo_renamed_since_is_still_carried_by_its_sha256(self):
        moved = self.open_pass4(entries=self.renamed_entries("segmenter_positive/p0.png", "segmenter_positive/p0_new.png"),
                                name="pass5")
        moved.prepare(self.proposer4, self.redrawer4)
        self.assertEqual(moved.carried(), {"segmenter_positive__p0_new"})

    def test_a_second_prepare_changes_nothing(self):
        files = (self.labels_dir / "pass4.verdicts.jsonl", self.mask_root / "pass4" / "r1" / "index.csv")
        before = [f.read_text() for f in files]
        self.open_pass4().prepare(self.proposer4, self.redrawer4)
        self.assertEqual([f.read_text() for f in files], before)

    def test_the_session_file_records_since_and_a_resume_with_another_is_refused(self):
        self.assertEqual(json.loads((self.labels_dir / "pass4.session.json").read_text())["since"], "pass9")
        with self.assertRaisesRegex(ValueError, "since"):
            self.open_pass4(since="pass1")
        self.assertEqual(seg_review.LabelSession("pass4", self.entries, None, self.labels_dir, self.mask_root).since,
                         "pass9")

    def label_set(self, name="set1"):
        """pass1's labels.csv as a label set: labels and masks, no session file (as scripts/make_pass14.py writes
        pass14)."""
        d = self.mask_root / name
        d.mkdir(parents=True)
        (d / "labels.csv").write_bytes((self.mask_root / "pass1" / "labels.csv").read_bytes())
        return name

    def test_a_label_set_is_rechecked_and_carried_from_its_labels(self):
        s = self.open_pass4(recheck=self.label_set(), name="pass7")
        s.prepare(self.proposer4, self.redrawer4)
        self.assertEqual(s.carried(), {"segmenter_positive__p0"})
        p0 = next(it for it in s.items if it["id"] == "segmenter_positive__p0")
        self.assertEqual(s.state(p0), ("accepted", 1, None))
        row = {r["id"]: r for r in s.write_labels()}["segmenter_positive__p0"]
        self.assertEqual((row["mask_sha256"], row["status"]), (self.pass1_labels["segmenter_positive__p0"]["mask_sha256"],
                                                              "accepted"))
        verdict = json.loads((self.labels_dir / "pass7.verdicts.jsonl").read_text().splitlines()[0])
        self.assertEqual((verdict["carried_from"], verdict["carried_round"], verdict["decision"]), ("set1", 1, "accept"))
        c = seg_review.create_label_app(s, self.redrawer4, "rule").test_client()
        shown = [self.info(c, i) for i in range(3)]
        self.assertEqual([(x["item"], x["round"], x["model"]) for x in shown],
                         [("pool__p1", 1, "set1"), ("internet_positive__p2", 1, "prop4"),
                          ("segmenter_positive__p6", 1, "prop4")])
        self.assertEqual(shown[0]["points"], {"include": [[0.5, 0.5]], "exclude": []})     # what drew p1's label
        p1 = next(it for it in s.items if it["id"] == "pool__p1")
        self.assertEqual(s.row(p1, 1)["mask_sha256"], self.pass1_labels["pool__p1"]["mask_sha256"])

    def test_a_label_set_rechecked_in_full_shows_every_positive(self):
        s = seg_review.LabelSession("pass8", self.entries, {"proposer": "prop4", "redraw": "redraw4",
                                                            "recheck": self.label_set(), "rounds": 3},
                                    self.labels_dir, self.mask_root)
        s.prepare(self.proposer4, self.redrawer4)
        self.assertEqual((len(s.shown()), s.carried()), (4, set()))
        p0 = next(it for it in s.items if it["id"] == "segmenter_positive__p0")
        self.assertEqual(s.row(p0, 1)["mask_sha256"], self.pass1_labels["segmenter_positive__p0"]["mask_sha256"])

    def test_a_label_sets_photo_renamed_since_is_found_by_its_sha256(self):
        s = self.open_pass4(recheck=self.label_set(), entries=self.renamed_entries(), name="pass7")
        s.prepare(self.proposer4, self.redrawer4)
        p1 = next(it for it in s.items if it["id"] == "pool__p1_renamed")
        self.assertEqual(s.row(p1, 1)["mask_sha256"], self.pass1_labels["pool__p1"]["mask_sha256"])
        self.assertEqual(s.row(p1, 1)["path"], p1["path"])

    def test_since_needs_a_recheck_and_the_since_sessions_labels(self):
        with self.assertRaisesRegex(ValueError, "since needs --recheck"):
            seg_review.LabelSession("pass6", self.entries, {"proposer": "p", "redraw": "r", "since": "pass9"},
                                    self.labels_dir, self.mask_root)
        with self.assertRaisesRegex(FileNotFoundError, "pass0"):
            self.open_pass4(since="pass0", name="pass6").prepare(self.proposer4, self.redrawer4)


class TestSplitSession(SessionFixture):
    """Ticket ML-40 P2, D11: a session over the test split (test1), its own splits recorded in its file, never
    mixed with training or validation; pass1 is the fixture's training and validation session."""

    def open_test(self, name="test1", splits=("test",), **models):
        return seg_review.LabelSession(name, self.entries, {"proposer": "prop", "redraw": "redraw", "rounds": 3,
                                                            "splits": splits, **models},
                                       self.labels_dir, self.mask_root)

    def test_a_test_session_prepares_only_the_test_positives_and_negatives(self):
        s = self.open_test()
        redrawer = FakeDrawer("redraw")
        s.prepare(FakeDrawer("prop"), redrawer)
        self.assertEqual(redrawer.prepared, ["pool__p4"])
        self.assertEqual([it["id"] for it in s.shown()], ["pool__p4"])
        self.assertEqual(sorted(p.name for p in (self.mask_root / "test1" / "neg").iterdir()), ["negative__p5.png"])
        self.assertEqual(json.loads((self.labels_dir / "test1.session.json").read_text())["splits"], ["test"])

    def test_a_session_keeps_its_splits_and_a_resume_with_others_is_refused(self):
        self.open_test()
        self.assertEqual(seg_review.LabelSession("test1", self.entries, None, self.labels_dir, self.mask_root).splits,
                         ("test",))
        self.assertEqual(self.open_test(splits=None).splits, ("test",))     # an omitted --splits inherits
        with self.assertRaisesRegex(ValueError, "splits"):
            self.open_test(splits=("train", "validation"))
        with self.assertRaisesRegex(ValueError, "splits"):
            self.open_test(name="pass1", splits=("test",))

    def test_test_is_never_mixed_with_training_or_validation(self):
        for splits in (("train", "validation", "test"), ("validation", "test"), ("train",), ("holdout",)):
            with self.subTest(splits=splits), self.assertRaisesRegex(ValueError, "splits"):
                self.open_test(name="mixed", splits=splits)
        self.assertFalse((self.labels_dir / "mixed.session.json").exists())

    def test_status_of_a_test_session_writes_the_same_columns_and_counts_by_source(self):
        s = self.open_test()
        s.prepare(FakeDrawer("prop"), FakeDrawer("redraw"))
        c = seg_review.create_label_app(s, self.redrawer, "rule").test_client()
        self.post(c, "/decide/0", {"decision": "accept"})
        s.write_labels()
        self.session.write_labels()
        on_disk = (self.mask_root / "test1" / "labels.csv").read_text().splitlines()
        self.assertEqual(on_disk[0], (self.mask_root / "pass1" / "labels.csv").read_text().splitlines()[0])
        rows = list(csv.DictReader(on_disk))
        self.assertEqual([(r["id"], r["split"], r["status"]) for r in rows],
                         [("pool__p4", "test", "accepted"), ("negative__p5", "test", "negative")])
        rep = seg_review.report(rows, s.carried(), rounds=s.rounds)
        self.assertEqual((rep["by_source"], rep["negatives"]), ({"pool": {"accepted_r1": 1}}, 1))

    def test_the_fine_tune_refuses_a_test_session_and_a_photo_moved_to_test(self):
        """ML-40 R2: test1's labels never train, nor a training session's photo the dataset puts in test since."""
        from coffeecv import seg_finetune
        s = self.open_test()
        s.prepare(FakeDrawer("prop"), FakeDrawer("redraw"))
        self.post(seg_review.create_label_app(s, self.redrawer, "rule").test_client(), "/decide/0", {"decision": "accept"})
        s.write_labels()
        c = self.client()
        for i in range(3):
            self.post(c, f"/decide/{i}", {"decision": "accept"})
        self.session.write_labels()
        moved = [{**e, "split": "test"} if e["source"] == "pool" else e for e in self.entries]
        with mock.patch.object(seg_finetune, "LABELS_ROOT", self.mask_root):
            self.assertEqual(len(seg_finetune.label_rows("pass1", self.entries)), 4)
            with self.assertRaisesRegex(ValueError, "outside training and validation"):
                seg_finetune.label_rows("test1", self.entries)
            with self.assertRaisesRegex(ValueError, f"in test: {self.entries[1]['path']}"):
                seg_finetune.label_rows("pass1", moved)

    def label(self, *args):
        """`seg_review label --prepare-only` through main, on the fixture's photos, files and stand-in models."""
        real = seg_review.LabelSession

        def session(name, entries, models, labels_dir=self.labels_dir, mask_root=self.mask_root):
            return real(name, entries, models, labels_dir, mask_root)
        with (mock.patch.multiple(seg_review, load_seg_dataset=lambda: self.entries, LabelSession=session,
                                  SegDrawer=FakeDrawer),
              mock.patch.object(seg_review.torch, "set_num_threads"), mock.patch("builtins.print")):
            seg_review.main(["label", "--proposer", "prop", "--redraw", "redraw", "--prepare-only", *args])

    def test_the_command_line_labels_the_splits_it_is_given(self):
        self.label("--session", "test1", "--splits", "test")
        self.assertEqual(json.loads((self.labels_dir / "test1.session.json").read_text())["splits"], ["test"])
        self.assertEqual(sorted(p.name for p in (self.mask_root / "test1" / "r1").glob("*.png")), ["pool__p4.png"])
        self.label("--session", "test1")                                     # a resume without --splits
        self.label("--session", "pass2")
        self.assertEqual(json.loads((self.labels_dir / "pass2.session.json").read_text())["splits"],
                         ["train", "validation"])
        with self.assertRaisesRegex(ValueError, "splits"):
            self.label("--session", "pass2", "--splits", "test")
        with self.assertRaisesRegex(ValueError, "splits"):
            self.label("--session", "test3", "--splits", "train,validation,test")

    def test_carry_and_recheck_refuse_a_source_with_other_splits(self):
        self.open_test()
        for name, splits, source in (("test2", ("test",), "pass1"), ("pass2", ("train", "validation"), "test1")):
            for how in ("carry", "recheck"):
                with self.subTest(session=name, how=how), self.assertRaisesRegex(ValueError, f"{source}.*splits"):
                    self.open_test(name=name, splits=splits, **{how: source})
                self.assertFalse((self.labels_dir / f"{name}.session.json").exists())

    def test_carry_refuses_a_label_set_holding_another_split(self):
        self.session.write_labels()
        d = self.mask_root / "set1"
        d.mkdir()
        (d / "labels.csv").write_bytes((self.mask_root / "pass1" / "labels.csv").read_bytes())   # train, validation
        with self.assertRaisesRegex(ValueError, "set1.*splits"):
            self.open_test(name="test2", carry="set1")
        self.open_test(name="pass2", splits=("train", "validation"), carry="set1")

    def test_a_session_file_without_splits_resumes_with_training_and_validation(self):
        meta = self.labels_dir / "pass1.session.json"
        meta.write_text(json.dumps({k: v for k, v in json.loads(meta.read_text()).items() if k != "splits"}))
        self.assertEqual(self.open().splits, ("train", "validation"))
        resumed = seg_review.LabelSession("pass1", self.entries, None, self.labels_dir, self.mask_root)
        self.assertEqual([it["id"] for it in resumed.items],
                         ["segmenter_positive__p0", "pool__p1", "internet_positive__p2"])


class SessionMasksStayOutOfGit(unittest.TestCase):
    """docs/agents/dvc.md, "Keeping git and DVC apart": a session's masks are gitignored from its first click,
    not only once `dvc add data/ml5_labels/<session>` writes its own .gitignore, and that `dvc add` still works
    with the rule in place (DVC refuses to write a .dvc file that git ignores). Run in a scratch repo carrying
    this repo's .gitignore."""

    SESSION = seg_review.MASK_ROOT.relative_to(REPO_ROOT) / "pass1"

    def git(self, root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=check)

    def ignored(self, root: Path, path: Path) -> bool:
        return self.git(root, "check-ignore", "-q", "--no-index", str(path), check=False).returncode == 0

    def test_masks_are_ignored_before_and_after_dvc_add_and_only_the_dvc_file_shows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.git(root, "init", "-q")
            (root / ".gitignore").write_text((REPO_ROOT / ".gitignore").read_text())
            mask = self.SESSION / "r1" / "dataset__x.png"
            for f in (mask, self.SESSION / "labels.csv"):
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_bytes(b"x")
                self.assertTrue(self.ignored(root, f), f)
            subprocess.run([sys.executable, "-m", "dvc", "init", "-q"], cwd=root, check=True)
            add = subprocess.run([sys.executable, "-m", "dvc", "add", "-q", str(self.SESSION)], cwd=root,
                                 capture_output=True, text=True)
            self.assertEqual(add.returncode, 0, add.stderr)
            self.assertTrue(self.ignored(root, mask))
            self.assertFalse(self.ignored(root, self.SESSION.with_suffix(".dvc")))
            untracked = self.git(root, "status", "--porcelain", "-uall").stdout.split("\n")
            self.assertEqual([x[3:] for x in untracked if x.startswith("??") and x[3:].startswith("data/")],
                             [self.SESSION.with_suffix(".dvc").as_posix()])


class EncodingCache(unittest.TestCase):
    """A stored encoding is of the photo the session reads. Since ML-19 P6 that is the canonical photo (turned by
    its EXIF orientation, colour-managed), not the original an encoding before then was made from, under the same
    sha256 key: canonical encodings live apart, so no pre-canonical one is ever read for a redraw."""

    def test_canonical_encodings_are_stored_apart_from_the_originals(self):
        root, w = Path("/x/emb"), "9bc2f87bd23d6e6d1f7b5beff910f98835c7c333fac73e695bac0bec685968f8"
        self.assertEqual(seg_review.embed_dir(root, w), root / "canonical" / "9bc2f87bd23d6e6d")
        self.assertNotEqual(seg_review.embed_dir(root, w), root / w[:16])   # where the originals' encodings are


@real_data
@unittest.skipUnless((MODELS_PRETRAINED / L0_WEIGHTS).exists(), "EfficientViT-SAM-L0 weights missing (dvc checkout)")
class RealRedraw(unittest.TestCase):
    """The redraw model as the page runs it: encoded once before the session and stored, then a click decodes
    the stored encoding through multi3 (D23), giving the mask a full run gives."""

    def test_a_redraw_from_the_stored_encoding_is_the_full_runs_multi3_mask(self):
        yy, xx = np.mgrid[:300, :400]
        rgb = np.full((300, 400, 3), 60, np.uint8)
        rgb[(yy - 150) ** 2 + (xx - 220) ** 2 < 90 ** 2] = (200, 160, 90)
        item, inc, exc = {"id": "x", "sha256": "ab" * 32}, [[0.55, 0.5]], [[0.1, 0.1]]
        with tempfile.TemporaryDirectory() as tmp:
            d = seg_review.SegDrawer("pretrained_l0", embed_root=Path(tmp))
            self.assertTrue(d.needs(item))
            d.prepare(item, rgb)
            self.assertFalse(d.needs(item))
            d.seg.encode(np.zeros_like(rgb))                     # another photo in between
            mask, iou = d.redraw(item, inc, exc)
        want, want_iou = BeanSegmenter(named_params("pretrained_l0")).predict_with_points(rgb, inc, exc, "multi3")
        self.assertTrue(np.array_equal(mask, want))
        self.assertEqual(iou, want_iou)


class PairedSession(unittest.TestCase):
    """D22: each test positive's two masks side by side, sides at random per photo, models hidden until the end."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.entries, self.dirs = [], [root / "masks" / "xl0_v1", root / "masks" / "xl0_v2"]
        index = {d: [] for d in self.dirs}
        for k, (source, split) in enumerate([("pool", "test"), ("segmenter_positive", "test"),
                                             ("internet_positive", "test"), ("pool", "train"), ("negative", "test")]):
            f = root / "dataset" / source / f"p{k}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((H, W, 3), 40 * k, np.uint8)).save(f)
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            self.entries.append({"path": str(f), "sha256": sha, "source": source, "split": split, "group": str(f)})
            for j, d in enumerate(self.dirs):
                m = rect(0, 0, 0.5, 1) if (k == 2 or j == 0) else rect(0.5, 0, 1, 1)   # p2: identical masks
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m).convert("1").save(d / f"id{k}.png")
                index[d].append({"id": f"id{k}", "path": str(f), "photo_sha256": sha, "mask_sha256": mask_sha256(m)})
        for d, rows in index.items():
            with open(d / "index.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
        self.decisions = root / "labels" / "p10.paired.jsonl"
        self.patch = mock.patch.object(seg_review, "load_photo", lambda p: np.array(Image.open(p)))
        self.patch.start()
        self.items = seg_review.paired_items(self.entries, self.dirs)
        self.c = seg_review.create_paired_app(self.items, self.decisions, 7, "the rule").test_client()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def post(self, i, body, code=200):
        r = self.c.post(f"/decide/{i}", json=body)
        self.assertEqual(r.status_code, code, r.get_data(as_text=True))
        return r.get_json()

    def test_only_test_positives_with_two_masks_each(self):
        self.assertEqual([it["source"] for it in self.items], ["pool", "segmenter_positive", "internet_positive"])
        (self.dirs[1] / "index.csv").write_text("id,path,photo_sha256,mask_sha256\n")
        with self.assertRaisesRegex(ValueError, "xl0_v2"):
            seg_review.paired_items(self.entries, self.dirs)

    def test_sides_are_drawn_per_photo_from_the_seed_and_recorded(self):
        orders = {seg_review.paired_sides(f"{k:064x}", 7) for k in range(40)}
        self.assertEqual(orders, {(0, 1), (1, 0)})                     # (left, right) as indexes: both occur
        self.assertEqual(seg_review.paired_sides("ab" * 32, 7), seg_review.paired_sides("ab" * 32, 7))
        left = seg_review.paired_sides(self.items[0]["photo_sha256"], 7)[0]
        self.post(0, {"side": "left", "decision": "accept"})
        self.post(0, {"side": "right", "decision": "decline", "reason": "beans missed"})
        rows = [json.loads(x) for x in self.decisions.read_text().splitlines()]
        self.assertEqual([(r["side"], r["models"], r["decision"]) for r in rows],
                         [("left", [self.items[0]["names"][left]], "accept"),
                          ("right", [self.items[0]["names"][1 - left]], "decline")])
        self.assertEqual(rows[0]["mask_sha256"], self.items[0]["masks"][left]["mask_sha256"])

    def test_model_names_are_hidden_until_every_mask_is_judged(self):
        for i in range(3):
            self.assertNotIn("xl0_v", self.c.get(f"/item/{i}").get_data(as_text=True))
        self.assertEqual(self.c.get("/reveal").status_code, 403)
        self.post(0, {"side": "left", "decision": "accept"})
        self.post(0, {"side": "right", "decision": "accept"})
        self.post(1, {"side": "left", "decision": "decline"})
        self.post(1, {"side": "right", "decision": "accept"})
        r = self.post(2, {"side": "both", "decision": "accept"})
        self.assertTrue(r["complete"])
        reveal = self.c.get("/reveal").get_json()
        self.assertEqual(sorted(reveal["models"]), ["xl0_v1", "xl0_v2"])
        self.assertEqual(reveal["verdicts"][self.items[2]["item"]], {"xl0_v1": "accept", "xl0_v2": "accept"})
        self.assertIn("xl0_v", self.c.get("/item/0").get_data(as_text=True))

    def test_identical_masks_are_judged_once(self):
        page = self.c.get("/item/2").get_data(as_text=True)
        self.assertIn('"identical": true', page)
        self.post(2, {"side": "left", "decision": "accept"}, 400)
        self.post(0, {"side": "both", "decision": "accept"}, 400)
        self.post(2, {"side": "both", "decision": "decline", "reason": "other"})
        row = json.loads(self.decisions.read_text().splitlines()[-1])
        self.assertEqual((row["side"], sorted(row["models"])), ("both", ["xl0_v1", "xl0_v2"]))

    def test_images(self):
        for url in ("/img/0/left.jpg", "/img/0/right.jpg?outline=0", "/img/2/both.jpg",
                    "/img/1/right/zoom.jpg?x=0.5&y=0.5"):
            r = self.c.get(url)
            self.assertEqual((r.status_code, r.mimetype), (200, "image/jpeg"), url)
        self.assertEqual(self.c.get("/img/0/both.jpg").status_code, 404)

    def judge(self, verdicts):
        """Judge every mask through the page: `verdicts` {item index: (xl0_v1 accepted, xl0_v2 accepted)}."""
        for i, (a, b) in verdicts.items():
            it = self.items[i]
            for side, ks in seg_review.shown_sides(it, 7).items():
                ok = (a, b)[ks[0]]
                self.post(i, {"side": side, "decision": "accept" if ok else "decline"})

    def test_paired_report_counts_pairs_by_model_not_by_side(self):
        with self.assertRaisesRegex(ValueError, "not judged"):
            seg_review.paired_verdicts(self.items, self.decisions, 7)
        self.judge({0: (True, False), 1: (False, True), 2: (True, True)})
        verdicts = seg_review.paired_verdicts(self.items, self.decisions, 7)
        self.assertEqual(verdicts[self.items[0]["item"]], {"xl0_v1": True, "xl0_v2": False})
        self.assertEqual(verdicts[self.items[2]["item"]], {"xl0_v1": True, "xl0_v2": True})   # one verdict, both
        empty, tiny, big = np.zeros((10, 10), bool), np.zeros((10, 10), bool), np.ones((10, 10), bool)
        tiny[0, 0] = True                                                   # 1% of the photo, under 0.083
        b1, b2 = "user_realworld", "2026-09__internet_proxy"            # by batch (ticket ML-8 D9)
        rep = seg_review.paired_report(self.items, verdicts, {"xl0_v1": [(b1, empty), (b1, tiny), (b2, big)],
                                                              "xl0_v2": [(b2, big)]}, 0.083)
        g = rep["groups"]
        self.assertEqual((g["pool"]["n"], g["pool"]["xl0_v1 only"]), (1, 1))
        self.assertEqual((g["segmenter_positive"]["n"], g["segmenter_positive"]["xl0_v2 only"],   # internet joins
                          g["segmenter_positive"]["both pass"]), (2, 1, 1))
        self.assertEqual({k: g["overall"][k] for k in ("both pass", "xl0_v1 only", "xl0_v2 only", "both fail")},
                         {"both pass": 1, "xl0_v1 only": 1, "xl0_v2 only": 1, "both fail": 0})
        self.assertEqual(g["overall"]["mcnemar_p"], 1.0)
        self.assertEqual({k: rep["negatives"]["xl0_v1"][k] for k in ("n", "empty", "empty_or_tiny")},
                         {"n": 3, "empty": 1, "empty_or_tiny": 2})
        self.assertEqual({k: rep["negatives"]["xl0_v2"][k] for k in ("n", "empty", "empty_or_tiny")},
                         {"n": 1, "empty": 0, "empty_or_tiny": 0})
        # ML-6 P7 (R1, D6): each model's test negatives per batch as well as overall
        self.assertEqual(rep["negatives"]["xl0_v1"]["by_batch"],
                         {b1: {"n": 2, "empty": 1, "empty_or_tiny": 2}, b2: {"n": 1, "empty": 0, "empty_or_tiny": 0}})
        self.assertEqual(rep["negatives"]["xl0_v2"]["by_batch"], {b2: {"n": 1, "empty": 0, "empty_or_tiny": 0}})
        self.assertEqual(json.loads(json.dumps(rep))["negatives"], rep["negatives"])      # --out writes it

    def test_tiny_threshold_is_half_the_smallest_accepted_mask_of_the_chosen_model(self):
        self.judge({0: (True, False), 1: (False, True), 2: (True, True)})
        verdicts = seg_review.paired_verdicts(self.items, self.decisions, 7)
        ids = [it["item"] for it in self.items]
        areas = {ids[0]: 0.30, ids[1]: 0.05, ids[2]: 0.20}                  # item 1's xl0_v1 mask was declined
        t = seg_review.tiny_threshold(self.items, verdicts, "xl0_v1", areas, 0.083)
        self.assertEqual((t["new"], t["from_n_accepted"]), (0.1, 2))
        self.assertEqual(t["under_old"], [self.items[1]["path"]])
        self.assertEqual(t["under_new"], [self.items[1]["path"]])

    def test_an_accepted_empty_mask_sets_no_threshold(self):
        """XL0-v5's test split (2026-10-26): the owner accepted empty masks on photos with no pile (the accept
        rule's point 4); half of 0 would let every speck crop. The smallest non-empty accepted mask sets it."""
        self.judge({0: (True, False), 1: (False, True), 2: (True, True)})
        verdicts = seg_review.paired_verdicts(self.items, self.decisions, 7)
        ids = [it["item"] for it in self.items]
        areas = {ids[0]: 0.0, ids[1]: 0.05, ids[2]: 0.20}
        t = seg_review.tiny_threshold(self.items, verdicts, "xl0_v1", areas, 0.083)
        self.assertEqual((t["new"], t["from_n_accepted"], t["accepted_empty"]), (0.1, 1, 1))
        self.assertEqual(t["under_new"], [self.items[0]["path"], self.items[1]["path"]])


class PairedDifferingWithLabels(PairedSession):
    """ML-40 D6 (c): only the test positives whose two masks differ (IoU below a bar), each beside the owner's own
    label of the photo from a labelling session (test1), which is shown and never judged."""

    def setUp(self):
        super().setUp()
        root = Path(self.tmp.name)
        self.label_rows = []
        for k, e in enumerate(self.entries[:2]):                    # p0 and p1 labelled; p2 dropped
            m = rect(0, 0, 0.75, 1)
            f = root / "labels_masks" / f"l{k}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m).convert("1").save(f)
            self.label_rows.append({"photo_sha256": e["sha256"], "status": "accepted", "mask": str(f),
                                    "mask_sha256": mask_sha256(m)})
        self.label_rows.append({"photo_sha256": self.entries[2]["sha256"], "status": "dropped", "mask": "",
                                "mask_sha256": ""})
        self.items = seg_review.paired_items(self.entries, self.dirs, labels=self.label_rows)
        self.c = seg_review.create_paired_app(self.items, self.decisions, 7, "the rule").test_client()

    def test_the_two_masks_iou_and_the_photos_below_the_bar(self):
        self.assertEqual([it["iou"] for it in self.items], [0.0, 0.0, 1.0])     # halves apart; p2 identical
        kept = seg_review.differing(self.items, 0.95)
        self.assertEqual([it["source"] for it in kept], ["pool", "segmenter_positive"])
        self.assertEqual(seg_review.differing(self.items, 0.0), [])

    def test_each_photo_carries_its_label_or_none_when_the_session_dropped_it(self):
        self.assertEqual([it["label"] is not None for it in self.items], [True, True, False])
        self.assertEqual(self.items[0]["label"]["mask_sha256"], self.label_rows[0]["mask_sha256"])

    def test_the_label_is_shown_and_never_judged(self):
        page = self.c.get("/item/0").get_data(as_text=True)
        self.assertIn('"label": true', page)
        r = self.c.get("/img/0/label.jpg")
        self.assertEqual((r.status_code, r.mimetype), (200, "image/jpeg"))
        self.assertEqual(self.c.get("/img/0/label/zoom.jpg?x=0.5&y=0.5").status_code, 200)
        self.post(0, {"side": "label", "decision": "accept"}, 400)
        self.assertIn('"label": false', self.c.get("/item/2").get_data(as_text=True))
        self.assertEqual(self.c.get("/img/2/label.jpg").status_code, 404)

    def test_without_labels_the_page_is_as_before(self):
        items = seg_review.paired_items(self.entries, self.dirs)
        self.assertEqual([it["label"] for it in items], [None, None, None])
        c = seg_review.create_paired_app(items, self.decisions, 7, "the rule").test_client()
        self.assertEqual(c.get("/img/0/label.jpg").status_code, 404)


class McNemar(unittest.TestCase):
    def test_exact_two_sided_p(self):
        self.assertEqual(seg_review.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(seg_review.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(seg_review.mcnemar_exact(9, 1), 2 * 11 / 1024)
        self.assertEqual(seg_review.mcnemar_exact(3, 3), 1.0)


if __name__ == "__main__":
    unittest.main()
