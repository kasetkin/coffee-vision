"""The answer-parts module (ticket OPS-32 P1, D1, D5, D8, D9). Plain unittest.

    python -m unittest tests.test_answer_parts

coffeecv/answer_parts.py holds an answer's vocabulary (GLOSSARY.md "Answer", "Part", "Error outcome") and four
functions, which are what these tests hold: reading an answer's text into its parts, building a photo's progress lines,
naming what is wrong with one progress line against a stage list, and the latest stage so far, which --verify's check
and the timeline's schema share. Each caller words the problems itself: --verify's words are held in
tests/test_answer_check.py.
"""
from __future__ import annotations

import unittest

from coffeecv import answer_parts as ap


def progress(stage: str, ahead: int | None = None, eta_s=5) -> dict:
    return {"part": "progress", "stage": stage, **({"ahead": ahead} if ahead is not None else {}), "eta_s": eta_s}


class Vocabulary(unittest.TestCase):
    def test_the_stages_in_the_order_a_photo_passes_them(self):   # OPS-8 D9, OPS-30 D7
        self.assertEqual(ap.STAGES, ("waiting_to_canonicalize", "canonicalizing", "queued", "crossing", "classifying"))

    def test_the_stages_before_the_photos_turn_carry_its_photos_ahead(self):   # OPS-8 D8, OPS-30 D7
        self.assertEqual(ap.MIN_AHEAD, {"waiting_to_canonicalize": 0, "queued": 1})

    def test_the_parts_and_the_error_outcomes(self):
        self.assertEqual(ap.PARTS, ("progress", "preview", "segmentation", "classification", "error"))
        self.assertEqual(ap.PROGRESS_KEYS, ("part", "stage", "ahead", "eta_s"))
        self.assertEqual(ap.ERROR_OUTCOMES, ("offline", "busy", "failed", "refused"))


class ReadAnswer(unittest.TestCase):
    def test_each_line_is_a_part(self):
        text = '{"part": "progress", "stage": "crossing", "eta_s": 4}\n{"part": "classification"}\n'
        self.assertEqual(ap.read_answer(text), [progress("crossing", eta_s=4), {"part": "classification"}])

    def test_a_line_that_is_not_a_json_object_is_named_so(self):
        self.assertEqual(ap.read_answer('{"part": "preview"}\n{"part": "classif\n[1, 2]\n\n'),
                         [{"part": "preview"}, {"part": "not JSON"}, {"part": "not an object"}, {"part": "not JSON"}])

    def test_no_text_no_parts(self):
        self.assertEqual(ap.read_answer(""), [])


class ProgressLines(unittest.TestCase):
    """What the front writes when it tells a photo's stage (OPS-8 D8, D9; OPS-30 D7), given the stage it told last."""

    def test_ahead_only_while_the_photo_waits(self):
        self.assertEqual(ap.progress_lines(None, "waiting_to_canonicalize", 0, 12),
                         [{"part": "progress", "stage": "waiting_to_canonicalize", "ahead": 0, "eta_s": 12}])
        self.assertEqual(ap.progress_lines("waiting_to_canonicalize", "canonicalizing", 0, 9),
                         [{"part": "progress", "stage": "canonicalizing", "eta_s": 9}])
        self.assertEqual(ap.progress_lines("canonicalizing", "queued", 2, 30),
                         [{"part": "progress", "stage": "queued", "ahead": 2, "eta_s": 30}])
        self.assertEqual(ap.progress_lines("queued", "crossing", 0, 7),
                         [{"part": "progress", "stage": "crossing", "eta_s": 7}])

    def test_a_crossing_over_between_two_lines_is_told_before_classifying(self):   # D9
        for told in (None, "waiting_to_canonicalize", "canonicalizing", "queued"):
            with self.subTest(told=told):
                self.assertEqual(ap.progress_lines(told, "classifying", 0, 3),
                                 [{"part": "progress", "stage": "crossing", "eta_s": 3},
                                  {"part": "progress", "stage": "classifying", "eta_s": 3}])

    def test_classifying_after_crossing_or_again_is_told_alone(self):
        for told in ("crossing", "classifying"):
            with self.subTest(told=told):
                self.assertEqual(ap.progress_lines(told, "classifying", 0, 3),
                                 [{"part": "progress", "stage": "classifying", "eta_s": 3}])

    def test_the_keys_in_the_order_the_front_writes_them(self):   # the answer's bytes stay (R1)
        for lines in (ap.progress_lines(None, "queued", 1, 5), ap.progress_lines(None, "classifying", 0, 5)):
            for line in lines:
                self.assertEqual(list(line), [k for k in ap.PROGRESS_KEYS if k in line])

    def test_every_line_built_passes_the_check(self):
        for told in (None, *ap.STAGES):
            for stage in ap.STAGES:
                with self.subTest(told=told, stage=stage):
                    after = None
                    for line in ap.progress_lines(told, stage, 1, 5):
                        self.assertEqual(ap.progress_line_problems(line, ap.STAGES, after=after), {})
                        after = ap.latest_stage(after, line["stage"], ap.STAGES)


class ProgressLineProblems(unittest.TestCase):
    """One progress line against a stage list (D9): its keys, its stage known and in order, the ahead rule, eta_s."""

    def test_a_good_line_has_none(self):
        for line in (progress("waiting_to_canonicalize", 0), progress("canonicalizing"), progress("queued", 1),
                     progress("crossing"), progress("classifying")):
            with self.subTest(line=line):
                self.assertEqual(ap.progress_line_problems(line, ap.STAGES), {})

    def test_each_problem_named(self):
        for line, want in ((progress("waiting"), {ap.UNKNOWN_STAGE: None}),
                           ({**progress("crossing"), "stage": 1}, {ap.UNKNOWN_STAGE: None}),
                           ({"part": "progress"}, {ap.UNKNOWN_STAGE: None}),
                           ({**progress("crossing"), "note": "x", "b": 1}, {ap.UNKNOWN_KEYS: ["b", "note"]}),
                           (progress("crossing", eta_s=0), {ap.ETA_S: None}),
                           (progress("crossing", eta_s=2.5), {ap.ETA_S: None}),
                           (progress("crossing", eta_s=True), {ap.ETA_S: None}),
                           ({"part": "progress", "stage": "crossing"}, {ap.ETA_S: None}),
                           (progress("queued"), {ap.NO_AHEAD: 1}),
                           (progress("waiting_to_canonicalize"), {ap.NO_AHEAD: 0}),
                           (progress("queued", 0), {ap.AHEAD_OUT_OF_RANGE: 1}),
                           (progress("waiting_to_canonicalize", -1), {ap.AHEAD_OUT_OF_RANGE: 0}),
                           ({**progress("queued"), "ahead": True}, {ap.AHEAD_OUT_OF_RANGE: 1}),
                           ({**progress("queued"), "ahead": 1.0}, {ap.AHEAD_OUT_OF_RANGE: 1}),
                           (progress("crossing", 1), {ap.AHEAD_WHERE_NONE: None}),
                           (progress("canonicalizing", 0), {ap.AHEAD_WHERE_NONE: None})):
            with self.subTest(line=line):
                self.assertEqual(ap.progress_line_problems(line, ap.STAGES), want)

    def test_an_unknown_stage_is_checked_no_further(self):
        self.assertEqual(ap.progress_line_problems({"part": "progress", "stage": "x", "z": 1, "ahead": 0}, ap.STAGES),
                         {ap.UNKNOWN_KEYS: ["z"], ap.UNKNOWN_STAGE: None})

    def test_every_problem_of_a_line_in_order(self):
        line = {"part": "progress", "stage": "crossing", "ahead": 1, "eta_s": 0, "note": "x"}
        problems = ap.progress_line_problems(line, ap.STAGES, after="classifying")
        self.assertEqual(list(problems), [ap.UNKNOWN_KEYS, ap.OUT_OF_ORDER, ap.ETA_S, ap.AHEAD_WHERE_NONE])
        self.assertEqual(problems[ap.OUT_OF_ORDER], "classifying")

    def test_the_order_against_the_latest_stage_before(self):
        self.assertEqual(ap.progress_line_problems(progress("queued", 1), ap.STAGES, after="crossing"),
                         {ap.OUT_OF_ORDER: "crossing"})
        for after in (None, "waiting_to_canonicalize", "queued"):
            with self.subTest(after=after):
                self.assertEqual(ap.progress_line_problems(progress("queued", 1), ap.STAGES, after=after), {})

    def test_the_latest_stage_so_far(self):   # what the next line's `after` is
        self.assertEqual(ap.latest_stage(None, "queued", ap.STAGES), "queued")
        self.assertEqual(ap.latest_stage("queued", "crossing", ap.STAGES), "crossing")
        self.assertEqual(ap.latest_stage("crossing", "queued", ap.STAGES), "crossing")   # a line out of order
        self.assertEqual(ap.latest_stage("crossing", "crossing", ap.STAGES), "crossing")
        self.assertEqual(ap.latest_stage("classifying", "queued", ("queued", "crossing", "classifying")),
                         "classifying")

    def test_the_stage_list_is_the_callers(self):   # a version-3 timeline's stages
        v3 = ("queued", "crossing", "classifying")
        self.assertEqual(ap.progress_line_problems(progress("canonicalizing"), v3), {ap.UNKNOWN_STAGE: None})
        self.assertEqual(ap.progress_line_problems(progress("queued", 2), v3), {})

    def test_the_keys_and_the_bounds_are_the_callers(self):   # the timeline's kept line: at_ms, no part, bounds
        kept = ("stage", "ahead", "eta_s", "at_ms")
        line = {"stage": "queued", "ahead": 1, "eta_s": 5, "at_ms": 100}
        self.assertEqual(ap.progress_line_problems(line, ap.STAGES, keys=kept), {})
        self.assertEqual(ap.progress_line_problems({**line, "part": "progress"}, ap.STAGES, keys=kept),
                         {ap.UNKNOWN_KEYS: ["part"]})
        self.assertEqual(ap.progress_line_problems({**line, "ahead": 101}, ap.STAGES, keys=kept, max_ahead=100),
                         {ap.AHEAD_OUT_OF_RANGE: 1})
        self.assertEqual(ap.progress_line_problems({**line, "ahead": 100, "eta_s": 3600}, ap.STAGES, keys=kept,
                                                   max_ahead=100, max_eta_s=3600), {})
        self.assertEqual(ap.progress_line_problems({**line, "eta_s": 3601}, ap.STAGES, keys=kept, max_eta_s=3600),
                         {ap.ETA_S: None})
        self.assertEqual(ap.progress_line_problems(progress("queued", 10**6, 10**6), ap.STAGES), {})   # no bounds


if __name__ == "__main__":
    unittest.main()
