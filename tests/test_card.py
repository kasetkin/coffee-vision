"""The card behind the training commands (ticket ML-46 P3; coffeecv/card.py, card_helper.py), with no card: a stub
network in the helper for its messages and failures, and the real helper on the CPU for the commands' numbers.

    python -m unittest tests.test_card
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from coffeecv import card
from coffeecv import fit_frozen_head as ffh
from coffeecv import seg_finetune as ft
from tests import test_frozen_head_resume as head_runs     # not its class by name: unittest would run its tests here too
from tests._card_helper_stub import DIGEST, network
from tests._tiers import real_data
from tests.test_head_augment import FakeBackbone
from tests.test_seg_finetune import HAVE_L0, SKIP_L0, ToyRuns, setUpModule, tearDownModule  # noqa: F401 -- the toy photos


def stub(mode: str = "ok", at: int = 1) -> list[str]:
    return [sys.executable, "-m", "tests._card_helper_stub", mode, str(at)]


def open_stub(mode: str = "ok", at: int = 1) -> card.Card:
    with contextlib.redirect_stdout(io.StringIO()):
        return card.Card("stub", DIGEST, (1, 3, 8, 8), lambda x: network(torch.from_numpy(x)).numpy(), stub(mode, at))


@real_data
class Messages(unittest.TestCase):
    def test_embeddings_come_back_in_order_and_equal_the_networks(self):
        c = open_stub()
        self.addCleanup(c.close)
        xs = [np.random.default_rng(i).standard_normal((2, 3, 64, 64), dtype=np.float32) for i in range(12)]
        for x, future in zip(xs, [c.submit(x) for x in xs]):
            np.testing.assert_array_equal(future.result()[0], network(torch.from_numpy(x)).numpy())
        with contextlib.redirect_stdout(io.StringIO()):
            c.check("later")
        self.assertEqual({k: c.record()["reference_checks"][k] for k in ("n", "not_identical")},
                         {"n": 2, "not_identical": 0})

    def test_the_identity_names_the_device_its_torch_and_its_environment(self):
        c = open_stub()
        self.addCleanup(c.close)
        self.assertEqual(c.identity()["device"], "cpu")
        self.assertEqual(c.identity()["torch"], str(torch.__version__))
        self.assertEqual(len(c.identity()["environment_sha256"]), 64)
        self.assertNotEqual(card.fingerprint(c), card.fingerprint(None))


@real_data
class Failures(unittest.TestCase):
    """Each stops the run with a CardError that says what happened. The helpers start side by side, 2-3 s each."""

    def test_at_the_start(self):
        def outcome(mode: str) -> str:
            try:
                open_stub(mode).close()
            except card.CardError as e:
                return str(e)
            return "it started"

        says = {"no_card": "no working card", "weights": "other weights", "drift": "reference check"}
        with ThreadPoolExecutor(len(says)) as pool:
            for (mode, want), got in zip(says.items(), pool.map(outcome, says)):
                with self.subTest(mode):
                    self.assertIn(want, got)

    def test_during_a_run(self):
        x = np.zeros((1, 3, 8, 8), np.float32)
        says_of = {"die": "exit code 3", "raise": "out of memory", "nan": "not finite", "hang": "does not answer"}
        with ThreadPoolExecutor(len(says_of)) as pool:
            cards = list(pool.map(lambda mode: open_stub(mode, at=3), says_of))
        for (mode, says), c in zip(says_of.items(), cards):
            with self.subTest(mode), mock.patch.object(card, "ANSWER_S", 3.0):
                try:
                    c.submit(x).result()
                    with self.assertRaisesRegex(card.CardError, says):
                        c.submit(x).result()
                finally:
                    if mode == "hang":
                        c._proc.kill()
                    c.close()

    def test_a_card_that_drifts_fails_its_next_check(self):
        c = open_stub("drift", at=3)
        self.addCleanup(c.close)
        with contextlib.redirect_stdout(io.StringIO()):
            c.check("epoch 1")
            with self.assertRaisesRegex(card.CardError, "epoch 2"):
                c.check("epoch 2")


class StubHead(FakeBackbone):
    """The stub network as a backbone: the CPU's side of the helper that runs it."""
    weights_sha256, readouts = DIGEST, ("cls_mean",)

    def features(self, x):
        self.seen += len(x)
        return {"cls_mean": network(x)}


@real_data
class HeadOnTheCard(head_runs.Resume):
    """fit_frozen_head through its command, --device cuda with the stub helper; a fit on it is the CPU's fit."""

    def on_card(self, out: Path, mode: str = "ok", at: int = 1) -> str:
        made, real = [], card.CardBackbone

        def on_stub(bb):
            made.append(real(bb, stub(mode, at), side=8))
            return made[-1]

        main = ffh.main
        try:
            with (mock.patch.object(card, "CardBackbone", on_stub),
                  mock.patch.object(ffh, "main", lambda argv: main([*argv, "--device", "cuda"]))):
                return self.run_main(out, StubHead())
        finally:
            for bb in made:
                bb.card.close()

    def test_a_fit_on_the_card_is_the_cpus_and_says_where_it_ran(self):
        self.run_main(self.tmp / "cpu", StubHead())
        log = self.on_card(self.tmp / "card")
        self.assertIn("card check, view chunk 3", log)
        cpu, on = (self.tmp / d / "smoke" / "s42" for d in ("cpu", "card"))
        self.assertEqual(self.outputs(on), self.outputs(cpu))
        self.assertEqual(json.loads((cpu / "config.json").read_text())["dino"]["device"], {"device": "cpu"})
        device = json.loads((on / "config.json").read_text())["dino"]["device"]
        self.assertGreaterEqual(device["reference_checks"]["n"], 7)     # the start, three splits, three chunks

    def test_a_card_that_dies_leaves_what_it_saved_and_the_cpu_does_not_resume_it(self):
        with self.assertRaisesRegex(card.CardError, "exit code 3"):
            self.on_card(self.tmp / "a", "die", at=6)
        self.assertTrue(list((self.tmp / "a" / "smoke" / "features").glob("*/fingerprint.json")))
        log = self.run_main(self.tmp / "a", StubHead())
        self.assertIn("deleting another run's saved features", log)
        self.assertIn("device", log)

    # Its own tests run in their module.
    test_a_run_stopped_in_its_views_and_run_again_gives_the_uninterrupted_fit = None
    test_saved_features_of_other_inputs_are_deleted_and_the_run_starts_fresh = None
    test_a_smoke_run_leaves_a_real_runs_features_and_a_real_run_deletes_them = None


@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class SegmenterOnTheCard(ToyRuns, unittest.TestCase):
    """seg_finetune through its command with the real helper, on the CPU at the run's threads: the overlap within a
    batch and the messages change no number (D10)."""

    def on_card(self, name: str, **kw) -> str:
        train = ft.train
        helper = [sys.executable, "-m", "coffeecv.card_helper", "--network", ft.FtParams.__name__]

        def with_helper(seed, cfg, p, *a, **k):
            helper[-1] = p.weights
            return train(seed, cfg, p, *a, **k, helper=[*helper, "--device", "cpu", "--threads", "2"])

        with mock.patch.object(ft, "train", with_helper):
            return self.run_main(name, extra=("--device", "cuda"), **kw)

    def test_a_run_through_the_helper_is_the_cpus_and_resumes_only_itself(self):
        self.run_main("cpu", epochs=2)
        log = self.on_card("card", epochs=2)
        self.assertIn("card check, epoch 2", log)
        self.assertEqual(self.without_seconds(self.card("card")["history"]),
                         self.without_seconds(self.card("cpu")["history"]))
        a, b = (torch.load(self.dir / "m" / f"{n}.pt", weights_only=True)["mask_decoder"] for n in ("cpu", "card"))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertEqual(self.card("cpu")["device"], {"device": "cpu"})
        self.assertEqual(self.card("card")["device"]["reference_checks"]["not_identical"], 0)
        self.on_card("resumed", epochs=2, interrupt_at=2)
        self.assertIn("resuming at epoch 2", self.on_card("resumed", epochs=2))
        self.assertEqual(self.without_seconds(self.card("resumed")["history"]),
                         self.without_seconds(self.card("cpu")["history"]))
        self.on_card("other", epochs=2, interrupt_at=2)
        self.assertIn("device differ", self.run_main("other", epochs=2))


if __name__ == "__main__":
    unittest.main()
