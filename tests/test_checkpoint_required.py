"""Ticket OPS-38 D3: the four scripts that load a classifier take `--checkpoint` with no default, so a run
that names none stops at argparse's usage error instead of reaching for a retired trainer's path. Plain
unittest; no model and no photo: each `main` exits while parsing its arguments.

    python -m unittest tests.test_checkpoint_required -v
"""
import contextlib
import io
import sys
import unittest
from unittest import mock

from coffeecv import build_ood_reference, fit_ood_probe, infer, ood_eval


class CheckpointRequired(unittest.TestCase):
    def assert_usage_error_without_checkpoint(self, main, *argv: str) -> None:
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["prog", *argv]), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("the following arguments are required: --checkpoint", stderr.getvalue())

    def test_infer(self):
        self.assert_usage_error_without_checkpoint(infer.main, "--images-dir", "photos")

    def test_ood_eval(self):
        self.assert_usage_error_without_checkpoint(ood_eval.main)

    def test_fit_ood_probe(self):
        self.assert_usage_error_without_checkpoint(fit_ood_probe.main)

    def test_build_ood_reference(self):
        self.assert_usage_error_without_checkpoint(build_ood_reference.main)


if __name__ == "__main__":
    unittest.main()
