"""The answer-parts module (ticket OPS-32 P1, D1, D5, D8, D9; OPS-33 P1, D2). Plain unittest.

    python -m unittest tests.test_answer_parts

coffeecv/answer_parts.py holds an answer's vocabulary (GLOSSARY.md "Answer", "Part", "Error outcome") and its
readings, which are what these tests hold: reading an answer's text into its parts, building a photo's progress lines,
naming what is wrong with one progress line and with a run of them against a stage list, which --verify's check and the
timeline's schema share, with a whole answer against the lines a release writes, and reading what an answer came to.
Each caller words the problems itself: --verify's words are held in tests/test_answer_check.py.
"""
from __future__ import annotations

import json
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


class ProgressRunProblems(unittest.TestCase):
    """A run of progress lines (OPS-33 D2): each line's problems by its index, its order against the latest stage told
    before it, for --verify's check and the timeline's schema alike."""

    def test_a_good_run_has_none(self):
        run = [progress("waiting_to_canonicalize", 2), progress("waiting_to_canonicalize", 0),
               progress("canonicalizing"), progress("queued", 2), progress("queued", 1), progress("crossing"),
               progress("classifying"), progress("classifying")]
        self.assertEqual(ap.progress_run_problems(run, ap.STAGES), {})
        self.assertEqual(ap.progress_run_problems([], ap.STAGES), {})

    def test_each_bad_line_by_its_index(self):
        run = [progress("queued", 1), progress("crossing", eta_s=0), progress("classifying"), progress("crossing", 1)]
        self.assertEqual(ap.progress_run_problems(run, ap.STAGES),
                         {1: {ap.ETA_S: None}, 3: {ap.OUT_OF_ORDER: "classifying", ap.AHEAD_WHERE_NONE: None}})

    def test_the_order_against_the_latest_stage_so_far(self):   # a line out of order does not move it back
        run = [progress("crossing"), progress("queued", 1), progress("canonicalizing"), progress("classifying")]
        self.assertEqual(ap.progress_run_problems(run, ap.STAGES),
                         {1: {ap.OUT_OF_ORDER: "crossing"}, 2: {ap.OUT_OF_ORDER: "crossing"}})

    def test_a_line_with_an_unknown_stage_does_not_move_it(self):
        run = [progress("queued", 1), progress("waiting"), progress("crossing"), progress("queued", 1)]
        self.assertEqual(ap.progress_run_problems(run, ap.STAGES),
                         {1: {ap.UNKNOWN_STAGE: None}, 3: {ap.OUT_OF_ORDER: "crossing"}})

    def test_a_line_that_is_not_an_object_is_named_so(self):   # a timeline's kept lines are the page's
        run = [progress("queued", 1), [1], progress("crossing")]
        self.assertEqual(ap.progress_run_problems(run, ap.STAGES), {1: {ap.NOT_AN_OBJECT: None}})

    def test_the_stages_keys_and_bounds_are_the_callers(self):   # a version-3 timeline's kept lines
        v3, kept = ("queued", "crossing", "classifying"), ("stage", "ahead", "eta_s", "at_ms")
        run = [{"stage": "queued", "ahead": 101, "eta_s": 5, "at_ms": 1}, {"stage": "canonicalizing", "eta_s": 5},
               {"stage": "crossing", "eta_s": 3601, "at_ms": 2}, {"stage": "classifying", "eta_s": 5, "part": "x"}]
        self.assertEqual(ap.progress_run_problems(run, v3, keys=kept, max_ahead=100, max_eta_s=3600),
                         {0: {ap.AHEAD_OUT_OF_RANGE: 1}, 1: {ap.UNKNOWN_STAGE: None}, 2: {ap.ETA_S: None},
                          3: {ap.UNKNOWN_KEYS: ["part"]}})


class AnswerProblems(unittest.TestCase):
    """A whole answer against the lines a release writes (OPS-33 D2): the front's (its preview, its progress lines)
    then the host's, in order; the preview once among the front's; and the front's progress lines as a run."""

    HOST = ["segmentation", "classification"]
    SEG, CLS, PREVIEW = {"part": "segmentation"}, {"part": "classification"}, {"part": "preview"}

    def problems(self, parts, preview=True, progress_=True, host=None):
        return ap.answer_problems(parts, self.HOST if host is None else host, preview=preview, progress=progress_)

    def test_a_good_answer_has_none(self):
        waited = [progress("canonicalizing"), self.PREVIEW, progress("queued", 1), progress("crossing"),
                  progress("classifying"), self.SEG, self.CLS]
        self.assertEqual(self.problems(waited), {})
        self.assertEqual(self.problems([self.PREVIEW, progress("crossing"), self.SEG, self.CLS]), {})   # pre-OPS-30
        self.assertEqual(self.problems([self.PREVIEW, self.SEG, self.CLS], progress_=False), {})   # no queue
        self.assertEqual(self.problems([self.PREVIEW, self.CLS], preview=False, progress_=False,
                                       host=["preview", "classification"]), {})   # before ML-37: the host's preview
        self.assertEqual(self.problems([progress("crossing"), self.SEG, self.CLS], preview=False), {})

    def test_parts_out_of_place(self):
        for parts in ([self.PREVIEW, progress("crossing"), self.CLS, self.SEG],
                      [self.PREVIEW, progress("crossing"), self.SEG],
                      [self.PREVIEW, progress("crossing"), self.SEG, progress("classifying"), self.CLS],
                      [self.PREVIEW, progress("crossing"), {"part": ap.NOT_JSON}, self.SEG, self.CLS],
                      [self.PREVIEW, progress("crossing"), self.SEG, self.CLS, self.CLS],
                      [self.PREVIEW, progress("crossing"), {"part": "error", "outcome": "failed"}]):
            with self.subTest(parts=[p["part"] for p in parts]):
                self.assertEqual(self.problems(parts), {ap.OUT_OF_PLACE: None})

    def test_the_fronts_lines_only_where_the_release_writes_them(self):
        self.assertEqual(self.problems([progress("crossing"), self.SEG, self.CLS], progress_=False),
                         {ap.OUT_OF_PLACE: None, ap.NO_PREVIEW: None})
        self.assertEqual(self.problems([self.PREVIEW, self.SEG, self.CLS], preview=False, progress_=False),
                         {ap.OUT_OF_PLACE: None})

    def test_the_preview_once(self):
        self.assertEqual(self.problems([progress("crossing"), self.SEG, self.CLS]), {ap.NO_PREVIEW: None})
        self.assertEqual(self.problems([self.PREVIEW, progress("crossing"), self.PREVIEW, self.SEG, self.CLS]),
                         {ap.PREVIEW_TWICE: 2})

    def test_the_progress_lines(self):
        self.assertEqual(self.problems([self.PREVIEW, self.SEG, self.CLS]), {ap.NO_PROGRESS: None})
        parts = [progress("crossing"), self.PREVIEW, progress("queued", 1), progress("classifying", eta_s=0),
                 self.SEG, self.CLS]
        self.assertEqual(self.problems(parts),   # indexed among the progress lines, from 0
                         {ap.PROGRESS_LINES: {1: {ap.OUT_OF_ORDER: "crossing"}, 2: {ap.ETA_S: None}}})

    def test_every_problem_named_together(self):   # the caller chooses which to say
        parts = [self.PREVIEW, progress("queued"), self.PREVIEW, self.CLS]
        self.assertEqual(self.problems(parts), {ap.OUT_OF_PLACE: None, ap.PREVIEW_TWICE: 2,
                                                ap.PROGRESS_LINES: {0: {ap.NO_AHEAD: 1}}})


class LastPart(unittest.TestCase):
    """What an answer came to (OPS-33): the part it ends with, its classification or its error, and the error's error
    outcome, always one of the four."""

    CLASSIFIED = {"part": "classification", "verdict": "accepted", "ranked": [{"id": "kenya", "p": 0.9}]}

    def test_a_classification(self):
        last = ap.last_part([progress("crossing"), {"part": "preview"}, {"part": "segmentation"}, self.CLASSIFIED])
        self.assertEqual(last, ap.LastPart(self.CLASSIFIED, None))

    def test_an_error_with_its_error_outcome(self):
        for outcome in ("offline", "busy", "failed", "refused"):
            with self.subTest(outcome=outcome):
                line = {"part": "error", "outcome": outcome, "message": "m"}
                self.assertEqual(ap.last_part([progress("queued", 1), line]), ap.LastPart(line, outcome))

    def test_an_error_without_an_outcome_failed(self):   # openapi: the host's, or an older release's
        line = {"part": "error", "message": "the classification failed"}
        self.assertEqual(ap.last_part([line]), ap.LastPart(line, "failed"))

    def test_an_error_outcome_not_one_of_the_four_failed(self):   # as the page reads it (errorLineOutcome)
        for outcome in ("weird", None, 3, "Busy"):
            with self.subTest(outcome=outcome):
                line = {"part": "error", "outcome": outcome}
                self.assertEqual(ap.last_part([line]).error_outcome, "failed")

    def test_the_first_to_end_the_answer(self):   # nothing after it is the answer's
        error = {"part": "error", "outcome": "busy"}
        self.assertEqual(ap.last_part([error, self.CLASSIFIED]), ap.LastPart(error, "busy"))
        self.assertEqual(ap.last_part([self.CLASSIFIED, error]), ap.LastPart(self.CLASSIFIED, None))

    def test_none_without_either(self):
        for parts in ([], [progress("crossing"), {"part": "preview"}], ap.read_answer("not json\n[1]\n")):
            with self.subTest(parts=parts):
                self.assertIsNone(ap.last_part(parts))


class FrontsPreview(unittest.TestCase):
    """The front's preview line (OPS-33 review): the first part that is not a progress line, when it is the preview
    (OPS-30 D8: after the progress lines since admission; first before OPS-30)."""

    PREVIEW = {"part": "preview", "jpeg": "x"}

    def test_the_first_part_after_the_progress_lines(self):
        for parts in ([self.PREVIEW, {"part": "segmentation"}],
                      [progress("canonicalizing"), self.PREVIEW, progress("queued", 1), {"part": "segmentation"}]):
            with self.subTest(parts=parts):
                self.assertIs(ap.fronts_preview(parts), self.PREVIEW)

    def test_none_when_that_part_is_not_the_preview(self):
        for parts in ([], [progress("crossing")], [{"part": "segmentation"}, self.PREVIEW],
                      [progress("crossing"), {"part": "classification"}, self.PREVIEW]):
            with self.subTest(parts=parts):
                self.assertIsNone(ap.fronts_preview(parts))

    def test_a_line_that_is_not_an_object_is_not_the_preview(self):   # check-preview reads with json.loads (OPS-32 D8)
        self.assertIsNone(ap.fronts_preview([[1], self.PREVIEW]))
        self.assertIsNone(ap.fronts_preview(ap.read_answer('[1]\n{"part": "preview"}\n')))


class Top1(unittest.TestCase):
    """The classification's top-1 id (OPS-33 review): the one reading of it that --verify's checks word their own way."""

    def classified(self, **kw) -> list[dict]:
        return [progress("crossing"), {"part": "classification", "verdict": "accepted", **kw}]

    def test_the_first_ranked_entrys_id(self):
        self.assertEqual(ap.top1(self.classified(ranked=[{"id": "kenya", "p": 0.9}, {"id": "peru", "p": 0.1}])),
                         "kenya")

    def test_none_without_a_classification(self):
        error = {"part": "error", "outcome": "busy", "message": "m"}
        for parts in ([], [progress("crossing")], [error], [error, *self.classified(ranked=[{"id": "kenya"}])]):
            with self.subTest(parts=parts):
                self.assertIsNone(ap.top1(parts))

    def test_none_without_a_ranked_id(self):
        for kw in ({}, {"ranked": []}, {"ranked": None}, {"ranked": [{"p": 1}]}, {"ranked": [3]}):
            with self.subTest(**kw):
                self.assertIsNone(ap.top1(self.classified(**kw)))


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
                    self.assertEqual(ap.progress_run_problems(ap.progress_lines(told, stage, 1, 5), ap.STAGES), {})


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


class PreviewLine(unittest.TestCase):
    """The front's preview line (ML-37 D15, D24; OPS-33 D3): the picture's JPEG bytes, base64."""

    def test_the_jpeg_in_base64_in_the_order_the_front_writes_it(self):   # the answer's bytes stay (R1)
        self.assertEqual(json.dumps(ap.preview_line(b"\xff\xd8\xff\xe0 a jpeg\xff\xd9")),
                         '{"part": "preview", "jpeg": "/9j/4CBhIGpwZWf/2Q=="}')

    def test_an_answer_with_it_has_its_preview(self):
        parts = [progress("canonicalizing"), ap.preview_line(b"\xff\xd8\xff\xd9"), progress("queued", 1),
                 {"part": "segmentation"}, {"part": "classification"}]
        self.assertEqual(ap.answer_problems(parts, ["segmentation", "classification"], preview=True, progress=True),
                         {})


class ErrorLine(unittest.TestCase):
    """The line that ends an answer without a classification (ML-37 D26; OPS-33 D1, D3): always with its error
    outcome, the front's and the host's alike."""

    def test_its_outcome_and_message_in_the_order_the_front_writes_them(self):   # the answer's bytes stay (R1)
        line = ap.error_line("busy", "The service is busy -- try again in a minute.")
        self.assertEqual(json.dumps(line), '{"part": "error", "outcome": "busy", '
                                           '"message": "The service is busy -- try again in a minute."}')

    def test_each_error_outcome_reads_back_as_itself(self):
        for outcome in ("offline", "busy", "failed", "refused"):
            with self.subTest(outcome=outcome):
                self.assertEqual(ap.last_part([ap.error_line(outcome, "m")]).error_outcome, outcome)

    def test_an_outcome_not_one_of_the_four_is_refused(self):
        for outcome in ("error", "Busy", "", None):
            with self.subTest(outcome=outcome):
                with self.assertRaises(ValueError):
                    ap.error_line(outcome, "m")


if __name__ == "__main__":
    unittest.main()
