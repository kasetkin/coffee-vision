"""The answer-parts module (ticket OPS-32 P1, D1, D5, D8, D9). Plain unittest.

    python -m unittest tests.test_answer_parts

coffeecv/answer_parts.py holds an answer's vocabulary (GLOSSARY.md "Answer", "Part", "Error outcome") and four
functions, which are what these tests hold: reading an answer's text into its parts, building a photo's progress lines,
saying what is wrong with an answer's parts (in --verify's words, which P3 compares byte for byte with the check it
replaces) and checking one progress line against a stage list (which the timeline's schema shares).
"""
from __future__ import annotations

import unittest

from coffeecv import answer_parts as ap


def progress(stage: str, ahead: int | None = None, eta_s=5) -> dict:
    return {"part": "progress", "stage": stage, **({"ahead": ahead} if ahead is not None else {}), "eta_s": eta_s}


PREVIEW = {"part": "preview", "jpeg_b64": "x"}
SEGMENTATION = {"part": "segmentation", "mask_png_b64": "x"}
CLASSIFIED = {"part": "classification", "verdict": "ok"}
HOST = ["segmentation", "classification"]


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
                    lines = ap.progress_lines(told, stage, 1, 5)
                    self.assertEqual(ap.check_parts([*lines, *[CLASSIFIED]], ["classification"], False, True)[2],
                                     [])


class CheckParts(unittest.TestCase):
    """--verify's check of an answer's parts (OPS-8 D9, D14; OPS-30 D3, D8), its verdicts and words those of
    release_probe.check_parts before OPS-32 (D8). (got, want, failures)."""

    def failures(self, *parts: dict, host=HOST, preview=True, progress_=True) -> list[str]:
        return ap.check_parts(list(parts), host, preview, progress_)[2]

    def test_got_and_want_in_verifys_words(self):
        self.assertEqual(ap.check_parts([PREVIEW, progress("crossing"), progress("classifying"), SEGMENTATION,
                                          CLASSIFIED], HOST, True, True),
                         ("preview, progress, progress, segmentation, classification",
                          "progress... with the preview among them, segmentation, classification", []))
        self.assertEqual(ap.check_parts([PREVIEW, SEGMENTATION, CLASSIFIED], HOST, True, False)[:2],
                         ("preview, segmentation, classification", "preview, segmentation, classification"))
        self.assertEqual(ap.check_parts([progress("crossing"), CLASSIFIED], ["classification"], False, True)[1],
                         "progress..., classification")
        self.assertEqual(ap.check_parts([CLASSIFIED], ["classification"], False, False)[:2],
                         ("classification", "classification"))
        self.assertEqual(ap.check_parts([{}, CLASSIFIED], ["classification"], False, False)[0], "None, classification")

    def test_the_preview_goes_out_among_the_progress_lines(self):   # OPS-30 D8; first, from a front before it
        for parts in ((PREVIEW, progress("crossing"), progress("classifying")),
                      (progress("waiting_to_canonicalize", 0), progress("canonicalizing"), PREVIEW,
                       progress("crossing"), progress("classifying")),
                      (progress("canonicalizing"), progress("queued", 1), PREVIEW, progress("crossing")),
                      (progress("canonicalizing"), progress("crossing"), progress("classifying"), PREVIEW),
                      (PREVIEW, progress("queued", 2), progress("queued", 1), progress("crossing"),
                       progress("crossing"), progress("classifying"))):
            with self.subTest(parts=[p.get("stage", p["part"]) for p in parts]):
                self.assertEqual(self.failures(*parts, SEGMENTATION, CLASSIFIED), [])

    def test_a_front_without_the_queue(self):   # before OPS-8: no progress line, and none allowed
        self.assertEqual(self.failures(PREVIEW, SEGMENTATION, CLASSIFIED, progress_=False), [])
        self.assertEqual(self.failures(PREVIEW, progress("crossing"), SEGMENTATION, CLASSIFIED, progress_=False),
                         ["public /analyze parts: got 'preview, progress, segmentation, classification', "
                          "want 'preview, segmentation, classification'"])

    def test_the_parts_wrong(self):
        want = "progress... with the preview among them, segmentation, classification"
        for parts, got in (((PREVIEW, progress("crossing"), CLASSIFIED, SEGMENTATION),
                            "preview, progress, classification, segmentation"),
                           ((PREVIEW, progress("crossing"), SEGMENTATION), "preview, progress, segmentation"),
                           ((progress("canonicalizing"), progress("crossing"), SEGMENTATION, CLASSIFIED),
                            "progress, progress, segmentation, classification"),
                           ((progress("canonicalizing"), PREVIEW, progress("crossing"), PREVIEW, SEGMENTATION,
                             CLASSIFIED), "progress, preview, progress, preview, segmentation, classification"),
                           ((PREVIEW, SEGMENTATION, progress("classifying"), CLASSIFIED),
                            "preview, segmentation, progress, classification"),
                           ((PREVIEW, {"part": "not JSON"}, SEGMENTATION, CLASSIFIED),
                            "preview, not JSON, segmentation, classification")):
            with self.subTest(got=got):
                self.assertEqual(self.failures(*parts), [f"public /analyze parts: got '{got}', want '{want}'"])

    def test_a_front_with_the_queue_that_sends_no_progress(self):   # D9: from crossing, to every photo
        self.assertEqual(self.failures(PREVIEW, SEGMENTATION, CLASSIFIED), ["public /analyze progress: no progress line"])

    def test_each_malformed_progress_line_in_verifys_words(self):
        say = "public /analyze progress: progress line 2"
        for line, words in (({"part": "progress", "stage": "crossing"},
                             [f"{say}'s eta_s is not a whole number of seconds, at least 1"]),
                            (progress("crossing", eta_s=0), [f"{say}'s eta_s is not a whole number of seconds, at least 1"]),
                            (progress("crossing", eta_s=2.5),
                             [f"{say}'s eta_s is not a whole number of seconds, at least 1"]),
                            (progress("crossing", eta_s=True),
                             [f"{say}'s eta_s is not a whole number of seconds, at least 1"]),
                            (progress("waiting"), [f"{say}'s stage is not one of waiting_to_canonicalize, "
                                                   "canonicalizing, queued, crossing, classifying"]),
                            (progress("crossing", 1), [f"{say} has ahead while crossing"]),
                            (progress("canonicalizing", 1), [f"{say}'s stage canonicalizing comes after crossing",
                                                             f"{say} has ahead while canonicalizing"]),
                            (progress("queued"), [f"{say}'s stage queued comes after crossing",
                                                  f"{say} is queued without ahead, a whole number at least 1"]),
                            ({**progress("crossing"), "note": "x", "a": 1}, [f"{say} has unknown keys: a, note"])):
            with self.subTest(line=line):
                self.assertEqual(self.failures(PREVIEW, progress("crossing"), line, SEGMENTATION, CLASSIFIED),
                                 words)

    def test_the_stages_before_the_queue(self):   # OPS-30 D7
        say = "public /analyze progress: progress line 1"
        self.assertEqual(self.failures(progress("waiting_to_canonicalize"), PREVIEW, SEGMENTATION, CLASSIFIED),
                         [f"{say} is waiting_to_canonicalize without ahead, a whole number at least 0"])
        self.assertEqual(self.failures(progress("waiting_to_canonicalize", -1), PREVIEW, SEGMENTATION, CLASSIFIED),
                         [f"{say} is waiting_to_canonicalize without ahead, a whole number at least 0"])
        self.assertEqual(self.failures(progress("queued", 0), PREVIEW, SEGMENTATION, CLASSIFIED),
                         [f"{say} is queued without ahead, a whole number at least 1"])

    def test_every_failure_of_every_line(self):
        lines = (progress("classifying"), {**progress("crossing", 1), "eta_s": 0, "x": 1}, progress("nope"),
                 progress("queued", 1))
        self.assertEqual(self.failures(*lines, PREVIEW, SEGMENTATION, CLASSIFIED), [
            "public /analyze progress: progress line 2 has unknown keys: x",
            "public /analyze progress: progress line 2's stage crossing comes after classifying",
            "public /analyze progress: progress line 2's eta_s is not a whole number of seconds, at least 1",
            "public /analyze progress: progress line 2 has ahead while crossing",
            "public /analyze progress: progress line 3's stage is not one of waiting_to_canonicalize, canonicalizing, "
            "queued, crossing, classifying",
            "public /analyze progress: progress line 4's stage queued comes after classifying"])

    def test_the_parts_checked_before_the_lines(self):   # wrong parts: the lines are not read
        self.assertEqual(self.failures(progress("nope"), SEGMENTATION),
                         ["public /analyze parts: got 'progress, segmentation', "
                          "want 'progress... with the preview among them, segmentation, classification'"])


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
