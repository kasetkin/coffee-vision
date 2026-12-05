"""The timeline's schema (ticket OPS-3 P3, D7, D17's layer 2). Plain unittest.

    python -m unittest tests.test_timeline_schema

coffeecv/timeline_schema.py is what the check service accepts on POST /timeline and what the reading script
(coffeecv/timelines.py) reads: known keys only, fixed sets of values, whole milliseconds in a range, IDs in nginx's
form, an example named in examples.json. These tests hold each refusal, and the page's sets to the schema's. Since
ML-37 (D25) the page sends version 2, with the segmentation's times beside the preview's; since OPS-8 (D19, D26)
version 3, with the progress lines it got, its wait for a place in the queue and the outcome cancelled; since OPS-30
(D7, D11) version 4, whose progress lines start at admission: waiting for the canonicalizer, then being canonicalized.
The reading script reads versions 1 to 3 too.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from coffeecv import timeline_schema as ts

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = ts.example_names(REPO / "webapp" / "static" / "examples" / "examples.json")
RID = "0123456789abcdef0123456789abcdef"
RID2 = "fedcba9876543210fedcba9876543210"


def timeline(**changes) -> dict:
    """A real-looking timeline: an own photo from Choose Photo, held in the browser 9 s while the queue was full, its
    first upload refused by a lost race, then sent again and answered; from its admission three photos ahead of it at
    the canonicalizer, then its canonicalization, its preview from the front before the photo crossed, two photos ahead
    of it in the queue, then the segmentation from the host (ML-37 D25, OPS-8 D16, D19, OPS-30 D7, D11)."""
    base = {"v": 4, "request_id": RID, "control": "choose_photo", "outcome": "answered",
            "pick_ms": 5200, "size_check_ms": 0, "place_wait_ms": 9000, "to_preview_ms": 1100, "preview_drawn_ms": 40,
            "to_segmentation_ms": 9100, "segmentation_drawn_ms": 25,
            "to_answer_ms": 11800, "answer_shown_ms": 12, "total_ms": 30400,
            "attempts": [{"request_id": RID2, "status": 503, "connect_ms": 80, "upload_ms": 900, "headers_ms": 20,
                          "wait_ms": 3000},
                         {"request_id": RID, "status": 200, "connect_ms": 0, "upload_ms": 950, "headers_ms": 8800}],
            "progress": [{"stage": "waiting_to_canonicalize", "ahead": 3, "eta_s": 41, "at_ms": 950},
                         {"stage": "canonicalizing", "eta_s": 36, "at_ms": 6100},
                         {"stage": "queued", "ahead": 2, "eta_s": 30, "at_ms": 11200},
                         {"stage": "queued", "ahead": 1, "eta_s": 16, "at_ms": 14500},
                         {"stage": "crossing", "eta_s": 5, "at_ms": 27900},
                         {"stage": "classifying", "eta_s": 4, "at_ms": 29000}]}
    base.update(changes)
    return {k: v for k, v in base.items() if v is not None}


class Accepts(unittest.TestCase):
    def test_a_real_timeline(self):
        self.assertEqual(ts.check(timeline(), EXAMPLES), timeline())

    def test_an_example(self):
        t = timeline(control="example", example="brazil-grinder", download_ms=400, pick_ms=None)
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_a_photo_refused_on_the_page_has_no_id(self):
        t = {"v": 4, "request_id": None, "control": "camera", "outcome": "refused_on_page", "size_check_ms": 1,
             "total_ms": 3000, "attempts": []}
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_a_rerun_names_the_first(self):   # "Use full photo instead"
        t = timeline(rerun_of=RID2, pick_ms=None)
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_the_probe_marker(self):
        self.assertEqual(ts.check(timeline(probe="verify"), EXAMPLES)["probe"], "verify")

    def test_every_control_and_outcome(self):
        for control in ts.CONTROLS:
            for outcome in ts.OUTCOMES:
                extra = {"example": "cappuccino"} if control == "example" else {}
                ts.check(timeline(control=control, outcome=outcome, **extra), EXAMPLES)


    def test_version_1_only_where_the_reader_asks_for_it(self):   # ML-37 D25: the logs keep the lines before it
        old = timeline(v=1, to_segmentation_ms=None, segmentation_drawn_ms=None, place_wait_ms=None, progress=None)
        self.assertEqual(ts.check(old, None, versions=ts.READ_VERSIONS), old)
        with self.assertRaises(ts.Invalid):
            ts.check(old, EXAMPLES)
        with self.assertRaises(ts.Invalid) as caught:   # the segmentation's times are version 2's only
            ts.check(timeline(v=1, place_wait_ms=None, progress=None), None, versions=ts.READ_VERSIONS)
        self.assertIn("unknown key", str(caught.exception))

    def test_version_2_only_where_the_reader_asks_for_it(self):   # OPS-8 D19: the lines from before the queue
        old = timeline(v=2, place_wait_ms=None, progress=None)
        self.assertEqual(ts.check(old, None, versions=ts.READ_VERSIONS), old)
        with self.assertRaises(ts.Invalid):
            ts.check(old, EXAMPLES)
        for key, value in (("place_wait_ms", 9000), ("progress", [])):   # version 3's only
            with self.subTest(key=key), self.assertRaises(ts.Invalid) as caught:
                ts.check({**old, key: value}, None, versions=ts.READ_VERSIONS)
            self.assertIn("unknown key", str(caught.exception))

    def test_version_3_only_where_the_reader_asks_for_it(self):   # OPS-30 D11: the lines from before OPS-30
        old = timeline(v=3, progress=[{"stage": "queued", "ahead": 2, "eta_s": 30, "at_ms": 1200},
                                      {"stage": "crossing", "eta_s": 5, "at_ms": 27900}])
        self.assertEqual(ts.check(old, None, versions=ts.READ_VERSIONS), old)
        with self.assertRaises(ts.Invalid):
            ts.check(old, EXAMPLES)
        for line in ({"stage": "waiting_to_canonicalize", "ahead": 1, "eta_s": 9, "at_ms": 900},
                     {"stage": "canonicalizing", "eta_s": 9, "at_ms": 900}):   # version 4's stages only
            with self.subTest(stage=line["stage"]), self.assertRaises(ts.Invalid) as caught:
                ts.check({**old, "progress": [line]}, None, versions=ts.READ_VERSIONS)
            self.assertIn("stage", str(caught.exception))

    def test_a_photo_admitted_with_the_canonicalizer_free_has_its_progress_from_its_canonicalization(self):
        t = timeline(place_wait_ms=None, progress=[{"stage": "canonicalizing", "eta_s": 14, "at_ms": 900},
                                                   {"stage": "crossing", "eta_s": 9, "at_ms": 5900}])
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_a_photo_waiting_for_the_canonicalizer_may_have_nothing_ahead(self):
        """OPS-30 D7: the canonicalizer is held until its holder's preview is made, and the holder may have left the
        queue by then (answered, or its visitor gone), so a photo can wait for it with no photo ahead. Queued, never."""
        t = timeline(progress=[{"stage": "waiting_to_canonicalize", "ahead": 0, "eta_s": 12, "at_ms": 900}])
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_a_photo_cancelled_while_it_waited_for_a_place(self):   # OPS-8 D16, D26: never uploaded
        t = {"v": 4, "request_id": None, "control": "camera", "outcome": "cancelled", "size_check_ms": 1,
             "place_wait_ms": 41000, "total_ms": 46000, "attempts": []}
        self.assertEqual(ts.check(t, EXAMPLES), t)

    def test_a_photo_with_nothing_ahead_has_its_progress_from_its_turn(self):   # D9: crossing first
        for first in ("crossing", "classifying"):
            with self.subTest(first=first):
                t = timeline(place_wait_ms=None, progress=[{"stage": first, "eta_s": 9, "at_ms": 900}])
                self.assertEqual(ts.check(t, EXAMPLES), t)
        self.assertEqual(ts.check(timeline(progress=[]), EXAMPLES)["progress"], [])


class Refuses(unittest.TestCase):
    def refused(self, data, why: str = ""):
        with self.assertRaises(ts.Invalid) as caught:
            ts.check(data, EXAMPLES)
        self.assertIn(why, str(caught.exception))
        return str(caught.exception)

    def test_not_an_object(self):
        for data in ([], "x", 3, None):
            with self.subTest(data=data):
                self.refused(data)

    def test_an_unknown_key_without_echoing_it(self):
        why = self.refused(timeline(**{"<script>": 1}), "unknown key")
        self.assertNotIn("script", why)
        attempt = {**timeline()["attempts"][0], "ip": "203.0.113.9"}
        self.assertNotIn("203.0.113.9", self.refused(timeline(attempts=[attempt]), "unknown key"))

    def test_a_missing_key(self):
        for key in ("v", "control", "outcome", "request_id", "attempts"):
            with self.subTest(key=key):
                data = timeline()
                del data[key]
                self.refused(data, key)

    def test_a_value_outside_its_set(self):
        self.refused(timeline(v=3), "v")
        self.refused(timeline(v=5), "v")
        self.refused(timeline(control="Choose Photo"), "control")
        self.refused(timeline(outcome="answered\n"), "outcome")
        self.refused(timeline(probe="yes"), "probe")
        self.assertNotIn("\n", self.refused(timeline(outcome="x\ny"), "outcome"))

    def test_an_example_only_from_the_list_and_only_with_its_control(self):
        self.refused(timeline(control="example", example="nope"), "example")
        self.refused(timeline(control="example"), "example")
        self.refused(timeline(example="cappuccino"), "example")

    def test_times_are_whole_milliseconds_from_0_to_10_minutes(self):
        for bad in (-1, 600_001, 1.5, True, "5", None, float("nan")):
            with self.subTest(bad=bad):
                self.refused({**timeline(), "total_ms": bad}, "total_ms")
                attempt = {**timeline()["attempts"][0], "wait_ms": bad}
                self.refused(timeline(attempts=[attempt]), "wait_ms")
        ts.check(timeline(total_ms=600_000, pick_ms=0), EXAMPLES)

    def test_ids_in_nginxs_form_only(self):
        for bad in ("abcd1234", RID.upper(), RID + "0", 7):
            with self.subTest(bad=bad):
                self.refused(timeline(request_id=bad), "request_id")
                self.refused(timeline(rerun_of=bad), "rerun_of")
                self.refused(timeline(attempts=[{"request_id": bad, "status": 200}]), "request_id")

    def test_progress(self):   # OPS-8 D8, D9: ahead while queued only, and never 0 there
        line = {"stage": "queued", "ahead": 1, "eta_s": 5, "at_ms": 100}
        waiting = {**line, "stage": "waiting_to_canonicalize"}   # OPS-30 D7: with its photos ahead too
        self.refused(timeline(progress={}), "progress")
        self.refused(timeline(progress=[line] * (ts.MAX_PROGRESS + 1)), "progress")
        self.refused(timeline(progress=[3]), "progress")
        for bad, why in (({**line, "stage": "waiting"}, "stage"),
                         ({**line, "stage": 1}, "stage"),
                         ({**line, "ahead": 0}, "ahead"),
                         ({**line, "ahead": ts.MAX_AHEAD + 1}, "ahead"),
                         ({**line, "ahead": True}, "ahead"),
                         ({k: v for k, v in line.items() if k != "ahead"}, "ahead"),
                         ({**line, "stage": "crossing"}, "ahead"),
                         ({**line, "stage": "canonicalizing"}, "ahead"),
                         ({k: v for k, v in waiting.items() if k != "ahead"}, "ahead"),
                         ({**waiting, "ahead": -1}, "ahead"),
                         ({**waiting, "ahead": ts.MAX_AHEAD + 1}, "ahead"),
                         ({**waiting, "ahead": False}, "ahead"),
                         ({**line, "eta_s": 0}, "eta_s"),
                         ({**line, "eta_s": ts.MAX_ETA_S + 1}, "eta_s"),
                         ({**line, "eta_s": 2.5}, "eta_s"),
                         ({k: v for k, v in line.items() if k != "eta_s"}, "eta_s"),
                         ({**line, "at_ms": -1}, "at_ms"),
                         ({k: v for k, v in line.items() if k != "at_ms"}, "at_ms"),
                         ({**line, "message": "x"}, "unknown key")):
            with self.subTest(bad=bad):
                self.refused(timeline(progress=[bad]), why)
        ts.check(timeline(progress=[{**line, "ahead": ts.MAX_AHEAD, "eta_s": ts.MAX_ETA_S}] * ts.MAX_PROGRESS),
                 EXAMPLES)

    def test_progress_in_the_order_a_photo_passes_the_stages(self):   # OPS-32 D9: the answer-parts module's check
        crossing, queued = {"stage": "crossing", "eta_s": 5, "at_ms": 100}, {"stage": "queued", "ahead": 1, "eta_s": 5,
                                                                             "at_ms": 90}
        self.assertEqual(self.refused(timeline(progress=[crossing, queued]), "stage"),
                         "a progress line's stage comes before one kept before it")
        self.refused(timeline(progress=[crossing, {**crossing, "stage": "classifying"}, queued]), "stage")
        ts.check(timeline(progress=[queued, crossing, crossing]), EXAMPLES)

    def test_a_version_3_timelines_progress_in_its_own_stages_order(self):   # the order's old case (OPS-8 D9)
        queued, crossing, classifying = ({"stage": "queued", "ahead": 2, "eta_s": 30, "at_ms": 1200},
                                         {"stage": "crossing", "eta_s": 5, "at_ms": 27900},
                                         {"stage": "classifying", "eta_s": 4, "at_ms": 29000})
        old = timeline(v=3, progress=[queued, {**queued, "ahead": 1}, crossing, classifying])
        self.assertEqual(ts.check(old, None, versions=ts.READ_VERSIONS), old)
        for progress in ([crossing, queued], [classifying, crossing], [queued, classifying, crossing]):
            with self.subTest(stages=[line["stage"] for line in progress]), self.assertRaises(ts.Invalid) as caught:
                ts.check({**old, "progress": progress}, None, versions=ts.READ_VERSIONS)
            self.assertEqual(str(caught.exception), "a progress line's stage comes before one kept before it")

    def test_room_for_every_line_a_photo_keeps(self):   # OPS-30 D11: the count grown for the two stages
        """The page keeps a line at each change of stage or of photos ahead. A photo admitted behind all 10 places'
        photos (9 in line and the one answered) is told 10 to 0 ahead at the canonicalizer, then canonicalizing, then
        queued behind the last of them, then crossing and classifying: 15 lines."""
        lines = ([{"stage": "waiting_to_canonicalize", "ahead": n, "eta_s": 60, "at_ms": 100} for n in range(10, -1, -1)]
                 + [{"stage": "canonicalizing", "eta_s": 20, "at_ms": 100},
                    {"stage": "queued", "ahead": 1, "eta_s": 15, "at_ms": 100}]
                 + [{"stage": s, "eta_s": 9, "at_ms": 100} for s in ("crossing", "classifying")])
        self.assertEqual(len(lines), 15)
        self.assertGreaterEqual(ts.MAX_PROGRESS, 15)
        ts.check(timeline(progress=lines), EXAMPLES)

    def test_attempts(self):
        self.refused(timeline(attempts={}), "attempts")
        self.refused(timeline(attempts=[{"status": 200}] * (ts.MAX_ATTEMPTS + 1)), "attempts")
        self.refused(timeline(attempts=[3]), "attempt")
        for bad in (99, 600, "200", True):
            with self.subTest(status=bad):
                self.refused(timeline(attempts=[{"request_id": RID, "status": bad}]), "status")
        ts.check(timeline(attempts=[{"request_id": None, "status": 0}]), EXAMPLES)   # a network failure: no status


class Parse(unittest.TestCase):
    def test_a_body_is_utf8_json_with_no_constants_and_no_duplicate_keys(self):
        self.assertEqual(ts.parse(json.dumps(timeline()).encode(), EXAMPLES), timeline())
        for body in (b"\xff", b"{", b'{"v": NaN}', b'{"v": Infinity}', b'{"v": 1, "v": 1}'):
            with self.subTest(body=body), self.assertRaises(ts.Invalid):
                ts.parse(body, EXAMPLES)

    def test_a_real_timeline_is_well_under_the_body_cap(self):
        fat = timeline(attempts=[{"request_id": RID, "status": 503, **{k: ts.MAX_MS for k in ts.ATTEMPT_TIMES}}]
                       * ts.MAX_ATTEMPTS, rerun_of=RID2, probe="verify",
                       progress=[{"stage": "waiting_to_canonicalize", "ahead": ts.MAX_AHEAD, "eta_s": ts.MAX_ETA_S,
                                  "at_ms": ts.MAX_MS}] * ts.MAX_PROGRESS,
                       **{k: ts.MAX_MS for k in ts.TIMES})
        ts.check(fat, EXAMPLES)
        self.assertLess(len(json.dumps(fat)), ts.MAX_BODY)


class ExampleList(unittest.TestCase):
    def test_the_example_list_is_read(self):
        self.assertEqual(EXAMPLES, {e["name"] for e in json.loads(
            (REPO / "webapp" / "static" / "examples" / "examples.json").read_text())["examples"]})

    def test_a_list_that_cannot_be_read_names_no_example(self):
        self.assertEqual(ts.example_names(REPO / "no-such-examples.json"), frozenset())


class ThePage(unittest.TestCase):
    """The page's side (P4), as text: it sends the schema's names, by beacon, once per photo. What runs is checked in a
    browser (the plan's P4 checks)."""

    SCRIPT = (REPO / "webapp" / "static" / "index.html").read_text().split("<script>", 1)[1]

    def test_the_pages_sets_are_the_schemas(self):
        for name, values in (("TIMELINE_CONTROLS", ts.CONTROLS), ("TIMELINE_OUTCOMES", ts.OUTCOMES),
                             ("TIMELINE_TIMES", ts.TIMES), ("TIMELINE_ATTEMPT_TIMES", ts.ATTEMPT_TIMES)):
            # TIMELINE_STAGES is held to coffeecv/answer_parts.py by tests/test_answer_parts_copies.py (OPS-32 D3).
            with self.subTest(name):
                found = re.search(rf"const {name} = \[([^\]]*)\]", self.SCRIPT)
                self.assertIsNotNone(found, f"the page has no {name}")
                self.assertEqual(tuple(re.findall(r"'([a-z_]+)'", found[1])), values)

    def test_every_outcome_the_page_ends_a_photo_with_is_the_schemas(self):
        """Each endRun('...') of the page, and each outcome its refusalOutcome() and errorLineOutcome() return (the
        second, ML-37 D26, an error line's word or failed; refused too since OPS-30 D6)."""
        ended = set(re.findall(r"endRun\('([a-z_]+)'", self.SCRIPT))
        for function in ("refusalOutcome", "errorLineOutcome"):
            found = re.search(rf"function {function}\(.*?\n\}}", self.SCRIPT, re.S)
            self.assertIsNotNone(found, f"the page has no {function}()")
            ended |= set(re.findall(r"'([a-z_]+)'", found[0]))
        self.assertEqual(ended, set(ts.OUTCOMES))
        line_outcome = re.search(r"function errorLineOutcome\(.*?\n\}", self.SCRIPT, re.S)[0]
        self.assertEqual(set(re.findall(r"'([a-z_]+)'", line_outcome)), {ts.OFFLINE, ts.BUSY, ts.FAILED, ts.REFUSED})

    def test_the_limits_are_the_schemas(self):
        self.assertIn(f"const TIMELINE_MAX_MS = {ts.MAX_MS};", self.SCRIPT)
        self.assertIn(f"const TIMELINE_VERSION = {ts.VERSION};", self.SCRIPT)
        for name, value in (("TIMELINE_MAX_ATTEMPTS", ts.MAX_ATTEMPTS), ("TIMELINE_MAX_PROGRESS", ts.MAX_PROGRESS),
                            ("TIMELINE_MAX_AHEAD", ts.MAX_AHEAD), ("TIMELINE_MAX_ETA_S", ts.MAX_ETA_S)):
            with self.subTest(name):
                self.assertIn(f"const {name} = {value};", self.SCRIPT)

    def test_the_stages_with_photos_ahead_come_from_timeline_min_ahead(self):   # OPS-30 D7
        # TIMELINE_MIN_AHEAD is held to coffeecv/answer_parts.py by tests/test_answer_parts_copies.py (OPS-32 D3).
        keep = re.search(r"function keepProgress\(.*?\n\}", self.SCRIPT, re.S)[0]
        self.assertNotIn("'queued'", keep)   # the stages with photos ahead come from TIMELINE_MIN_AHEAD only

    def test_it_sends_its_last_attempts_and_progress_lines_within_the_schemas_limits(self):   # OPS-8 D16, D19
        self.assertIn("r.attempts.slice(-TIMELINE_MAX_ATTEMPTS)", self.SCRIPT)
        self.assertIn("r.progress.length < TIMELINE_MAX_PROGRESS", self.SCRIPT)

    def test_it_is_sent_by_beacon_and_on_pagehide(self):
        self.assertIn("navigator.sendBeacon('/timeline'", self.SCRIPT)
        self.assertIn("addEventListener('pagehide'", self.SCRIPT)


if __name__ == "__main__":
    unittest.main()
