"""OPS-39 P1 (ticket D6): compare_experiments names each run's host and torch thread count, and warns once when
the known hosts or thread counts differ. Runs without the fields show `unknown` and do not warn.

On made runs in a made experiments/ dir (never the real record).

    python -m pytest tests/test_compare_hosts.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coffeecv import compare_experiments

WARNING = "WARNING: mixed machines"


def _metrics() -> dict:
    split = {"macro_f1": 0.8, "mcc": 0.7, "per_class": {"0": {"label": "Kenya", "f1": 0.8}}}
    return {"splits": {"val": split, "test": split}, "best_epoch": 1, "epochs_trained": 2}


class CompareHosts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.exp = Path(self.tmp.name)
        patch = mock.patch.object(compare_experiments, "EXPERIMENTS_DIR", self.exp)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def run_made(self, exp_id: int, seed: int = 1, **dino) -> None:
        d = self.exp / f"exp{exp_id}__made"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps(_metrics()))
        (d / "config.json").write_text(json.dumps({"seed": seed, "dino": dino}))

    def compare(self, *argv: str) -> str:
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["compare_experiments", *argv]), contextlib.redirect_stdout(out):
            compare_experiments.main()
        return out.getvalue()

    def test_different_hosts_warn_once(self):
        self.run_made(1, host="laptop", torch_threads=6)
        self.run_made(2, host="bighome", torch_threads=6)
        out = self.compare("2", "--vs", "1")
        self.assertIn("exp 1: host laptop, torch threads 6", out)
        self.assertIn("exp 2: host bighome, torch threads 6", out)
        self.assertEqual(out.count(WARNING), 1)

    def test_different_threads_warn_once(self):
        self.run_made(1, host="laptop", torch_threads=6)
        self.run_made(2, host="laptop", torch_threads=16)
        self.assertEqual(self.compare("2", "--vs", "1").count(WARNING), 1)

    def test_same_host_and_threads_do_not_warn(self):
        self.run_made(1, host="laptop", torch_threads=6)
        self.run_made(2, host="laptop", torch_threads=6)
        self.assertNotIn(WARNING, self.compare("2", "--vs", "1"))

    def test_missing_fields_show_unknown_and_do_not_warn(self):
        self.run_made(1)
        self.run_made(2, host="laptop", torch_threads=6)
        out = self.compare("2", "--vs", "1")
        self.assertIn("exp 1: host unknown, torch threads unknown", out)
        self.assertNotIn(WARNING, out)

    def test_paired_runs_name_every_host_and_warn_once(self):
        for i, (seed, host) in enumerate([(1, "bighome"), (2, "bighome"), (1, "laptop"), (2, "laptop")], start=1):
            self.run_made(i, seed=seed, host=host, torch_threads=6)
        out = self.compare("1", "2", "--vs", "3", "4")
        for i, host in enumerate(["bighome", "bighome", "laptop", "laptop"], start=1):
            self.assertIn(f"exp {i}: host {host}, torch threads 6", out)
        self.assertEqual(out.count(WARNING), 1)

    def test_frozen_head_runs_without_epochs_compare(self):
        # A frozen-head fit records best_epoch and epochs_trained as null (exp301, exp302).
        for i in (1, 2):
            self.run_made(i, host="laptop", torch_threads=6)
            m = self.exp / f"exp{i}__made" / "metrics.json"
            m.write_text(json.dumps({**_metrics(), "best_epoch": None, "epochs_trained": None}))
        self.assertIn("per-class test f1", self.compare("2", "--vs", "1"))


if __name__ == "__main__":
    unittest.main()
