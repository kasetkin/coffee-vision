"""--verify's checks of /analyze's answer in webapp/deploy/answer_check.py (ticket OPS-32 D6, D7): check-parts, the
answer's parts in order and the front's progress lines well-formed (ML-37 D15, OPS-8 D9, D14), and check-preview, the
front's preview line through the domain (ML-37 D15). Plain unittest.

    python -m unittest tests.test_answer_check -v

check-parts runs as scripts/deploy_webapp.sh runs it: a bare interpreter on the script, from another directory, so the
script reaches the repo's coffeecv by its own path. Its lines are the ones deploy_webapp.sh notes, word for word
(OPS-32 D8). The bash excerpts of deploy_webapp.sh that call it are run in tests/test_queue_check.py.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "webapp" / "deploy" / "answer_check.py"
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
from answer_check import check_preview_cli  # noqa: E402

from tests.test_release_probe import CLASSIFICATION, _ellipse, _jpeg_b64, _segmentation  # noqa: E402

HOST = "segmentation, classification"
PREVIEW, SEGMENTATION = {"part": "preview"}, {"part": "segmentation"}


def progress(stage: str, ahead: int | None = None, **more) -> dict:
    return {"part": "progress", "stage": stage, **({"ahead": ahead} if ahead is not None else {}), "eta_s": 5, **more}


class CheckParts(unittest.TestCase):
    """check-parts on the command line, as deploy_webapp.sh calls it: what it prints and its exit code."""

    def run_check(self, text: str, *flags: str, host: str = HOST) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            answer = Path(tmp) / "answer.ndjson"
            answer.write_text(text)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            run = subprocess.run([sys.executable, str(SCRIPT), "check-parts", str(answer), "--host", host, *flags],
                                 capture_output=True, text=True, cwd=tmp, env=env)
        self.assertEqual(run.stderr, "")
        return run.returncode, run.stdout

    @staticmethod
    def answer(*parts) -> str:
        return "".join((p if isinstance(p, str) else json.dumps(p)) + "\n" for p in parts)

    def test_a_photo_that_waited_passes_with_its_parts_and_stages(self):
        code, out = self.run_check(self.answer(progress("canonicalizing"), PREVIEW, progress("queued", 2),
                                               progress("queued", 1), progress("crossing"), progress("classifying"),
                                               SEGMENTATION, CLASSIFICATION), "--preview", "--progress")
        self.assertEqual(code, 0, out)
        self.assertEqual(out, "ok    public /analyze parts: progress, preview, progress, progress, progress, progress, "
                              "segmentation, classification\n"
                              "ok    public /analyze progress: canonicalizing, queued 2, queued 1, crossing, "
                              "classifying\n")

    def test_a_front_without_the_queue_says_its_parts_only(self):
        code, out = self.run_check(self.answer(PREVIEW, SEGMENTATION, CLASSIFICATION), "--preview")
        self.assertEqual((code, out), (0, "ok    public /analyze parts: preview, segmentation, classification\n"))

    def test_parts_out_of_place_fail_with_what_was_wanted(self):
        code, out = self.run_check(self.answer(PREVIEW, "not json", SEGMENTATION, CLASSIFICATION), "--preview",
                                   "--progress")
        self.assertEqual(code, 1, out)
        self.assertEqual(out, "FAIL  public /analyze parts: got 'preview, not JSON, segmentation, classification', "
                              "want 'progress... with the preview among them, segmentation, classification'\n")

    def test_each_bad_progress_line_is_said(self):
        code, out = self.run_check(self.answer(progress("classifying", 1, eta_s=0, x=1), progress("crossing"),
                                               progress("queued"), PREVIEW, SEGMENTATION, CLASSIFICATION),
                                   "--preview", "--progress")
        self.assertEqual(code, 1, out)
        self.assertEqual(out.splitlines(), [
            "FAIL  public /analyze progress: progress line 1 has unknown keys: x",
            "FAIL  public /analyze progress: progress line 1's eta_s is not a whole number of seconds, at least 1",
            "FAIL  public /analyze progress: progress line 1 has ahead while classifying",
            "FAIL  public /analyze progress: progress line 2's stage crossing comes after classifying",
            "FAIL  public /analyze progress: progress line 3's stage queued comes after classifying",
            "FAIL  public /analyze progress: progress line 3 is queued without ahead, a whole number at least 1"])


class TestCheckPreview(unittest.TestCase):
    """check-preview (ML-37 D15, D24): --verify's check of the front's preview line in an answer through the domain:
    the first line after the front's progress lines (OPS-30 D8; the first line before it), a JPEG at most 1024 px on
    its long side, the size of the segmentation's mask, which the host scaled from the same photo by the same rule."""

    def run_check(self, parts: list) -> tuple[bool, str]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        answer = Path(tmp.name) / "answer.ndjson"
        answer.write_text("".join(json.dumps(p) + "\n" for p in parts))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                check_preview_cli(answer)
        except SystemExit as e:
            return e.code == 0, out.getvalue()
        return True, out.getvalue()

    def preview(self, size=(300, 400), fmt="JPEG") -> dict:
        return {"part": "preview", "jpeg": _jpeg_b64(size, fmt)}

    def test_the_fronts_preview_passes_and_is_summarised(self):
        passed, out = self.run_check([self.preview(), _segmentation(_ellipse()), CLASSIFICATION])
        self.assertTrue(passed, out)
        self.assertRegex(out, r"^preview: 300 x 400 JPEG, \d+ bytes, the mask's size\n$")

    def test_without_a_mask_only_its_size_limit_is_checked(self):
        passed, out = self.run_check([self.preview((768, 1024)), _segmentation(None), CLASSIFICATION])
        self.assertTrue(passed, out)

    def test_no_preview_first_fails(self):
        for parts in ([_segmentation(_ellipse()), CLASSIFICATION], [_segmentation(_ellipse()), self.preview()]):
            with self.subTest(first=parts[0]["part"]):
                passed, out = self.run_check(parts)
                self.assertFalse(passed, out)
                self.assertIn("FAIL: the answer's first line after its progress lines is not the preview", out)

    def test_the_preview_after_the_progress_lines_before_it(self):   # OPS-30 D8: the answer opens at admission
        lines = [{"part": "progress", "stage": "canonicalizing", "eta_s": 9},
                 {"part": "progress", "stage": "queued", "ahead": 1, "eta_s": 7}]
        passed, out = self.run_check([*lines, self.preview(), _segmentation(_ellipse()), CLASSIFICATION])
        self.assertTrue(passed, out)
        self.assertRegex(out, r"^preview: 300 x 400 JPEG, \d+ bytes, the mask's size\n$")
        passed, out = self.run_check([*lines, _segmentation(_ellipse()), self.preview(), CLASSIFICATION])
        self.assertFalse(passed, out)
        self.assertIn("FAIL: the answer's first line after its progress lines is not the preview", out)

    def test_a_preview_of_another_size_or_kind_fails(self):
        for preview, failure in ((self.preview((301, 402)), "FAIL: the preview is 301 x 402, the mask 300 x 400"),
                                 (self.preview((768, 1025)), "FAIL: the preview's long side is 1025 > 1024"),
                                 (self.preview(fmt="PNG"), "FAIL: the preview is a PNG, not a JPEG"),
                                 ({"part": "preview", "jpeg": "bm90IGFuIGltYWdl"}, "FAIL: the preview does not decode")):
            with self.subTest(failure=failure):
                seg = _segmentation(_ellipse()) if "mask" in failure else _segmentation(None)
                passed, out = self.run_check([preview, seg, CLASSIFICATION])
                self.assertFalse(passed, out)
                self.assertIn(failure, out)

    def test_a_4910_x_3776_photos_preview_has_its_masks_size(self):   # review P5: one size rule, front and host
        from coffeecv import preview
        # 3776 * 1024 / 4910 = 787.499...: Pillow's thumbnail made 788 rows, the host's round() 787.
        self.assertEqual(preview.size(4910, 3776), (1024, 787))
        jpeg = preview.jpeg(np.zeros((3776, 4910, 3), np.uint8))
        self.assertEqual(Image.open(io.BytesIO(jpeg)).size, (1024, 787))
        line = {"part": "preview", "jpeg": base64.b64encode(jpeg).decode("ascii")}
        passed, out = self.run_check([line, _segmentation(_ellipse(787, 1024)), CLASSIFICATION])
        self.assertTrue(passed, out)


if __name__ == "__main__":
    unittest.main()
