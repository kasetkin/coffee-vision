"""analysis/ml48 (ticket ML-48): averaged decoders, the recipes' epochs, and a mask's measure as in training."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from analysis.ml48 import average_decoders as avg, score_averages as sc
from coffeecv import seg_finetune as ft


def decoder(folder: str, name: str, seed: int, **other) -> Path:
    g = torch.Generator().manual_seed(seed)
    f = Path(folder) / f"{name}.pt"
    torch.save({"mask_decoder": {"a": torch.randn(4, 5, generator=g), "b": torch.randn(3, generator=g)},
                "base_weights_sha256": "w", "output": "multi3", "prompt": "box", **other}, f)
    return f


def weights(f: Path) -> dict:
    return torch.load(f, weights_only=True)["mask_decoder"]


class Average(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def test_a_decoder_averaged_with_itself_is_that_decoder(self):
        f = decoder(self.dir, "x", 1)
        for n in (2, 3, 10, 20):
            got, shas = avg.average([(f, 1 / n)] * n)
            self.assertTrue(all(torch.equal(v, weights(f)[k]) for k, v in got["mask_decoder"].items()), n)
            self.assertEqual(shas, [ft.sha256_file(f)] * n)
            self.assertEqual((got["base_weights_sha256"], got["output"], got["prompt"]), ("w", "multi3", "box"))

    def test_two_decoders_give_their_mean_by_hand(self):
        x, y = decoder(self.dir, "x", 1), decoder(self.dir, "y", 2)
        got = avg.average([(x, 0.25), (y, 0.75)])[0]["mask_decoder"]
        for k, v in got.items():
            self.assertEqual(v.dtype, torch.float32)
            self.assertTrue(torch.equal(v, (weights(x)[k].double() * 0.25 + weights(y)[k].double() * 0.75).float()))

    def test_another_base_output_or_prompt_is_refused(self):
        x = decoder(self.dir, "x", 1)
        for k in avg.SAME:
            with self.assertRaisesRegex(ValueError, k):
                avg.average([(x, 0.5), (decoder(self.dir, "y", 2, **{k: "other"}), 0.5)])

    def test_weights_that_do_not_sum_to_one_are_refused(self):
        with self.assertRaisesRegex(ValueError, "sum"):
            avg.average([(decoder(self.dir, "x", 1), 0.5)])


def epoch(n: int, iou: float) -> dict:
    return {"epoch": n, "val_area": [0.3, 0.3], "val_iou": [iou, iou], "neg_area": [0.0]}


class Recipes(unittest.TestCase):
    def test_the_best_epochs_leave_out_the_start_and_take_the_earlier_on_a_tie(self):
        epochs = [epoch(0, 1.0), epoch(1, 0.8), epoch(2, 0.9), epoch(3, 0.9), epoch(4, 0.7)]
        self.assertEqual(avg.best_epochs(epochs, 3), [2, 3, 1])

    def test_a_half_chooses_by_its_own_photos(self):
        a = {"epoch": 1, "val_area": [0.3, 0.3], "val_iou": [0.9, 0.1], "neg_area": [0.0, 0.5]}
        b = {"epoch": 2, "val_area": [0.3, 0.3], "val_iou": [0.5, 0.9], "neg_area": [0.0, 0.0]}
        self.assertEqual(avg.best_epochs([a, b], 1, {"val": [0], "neg_select": [0]}), [1])
        self.assertEqual(avg.best_epochs([a, b], 1, {"val": [1], "neg_select": [1]}), [2])

    def test_a_group_stays_whole_and_the_halves_are_even(self):
        ids = {"val": [f"v{i}" for i in range(40)], "neg_select": [f"n{i}" for i in range(11)]}
        group = {n: f"{n[0]}{int(n[1:]) // 3}" for v in ids.values() for n in v}
        h = avg.halves(ids, group)
        for role, names in ids.items():
            a, b = h["A"][role], h["B"][role]
            self.assertEqual(sorted(a + b), list(range(len(names))))
            self.assertFalse({group[names[i]] for i in a} & {group[names[i]] for i in b})
            self.assertLessEqual(abs(len(a) - len(b)), 3)

    def test_every_recipe_is_a_mean_and_each_run_weighs_the_same_between_runs(self):
        photos = {r: {"epochs": [epoch(n, 0.5 + n / 100) for n in range(1 + (16 if r.endswith("s123") else 40))]}
                  for r in avg.RUNS}
        half = {h: {"val": [i], "neg_select": [0]} for i, h in enumerate("AB")}
        got = avg.recipes(photos, half)
        self.assertEqual(len(got), 99)
        for name, sources in got.items():
            self.assertAlmostEqual(sum(w for _, _, w in sources), 1, msg=name)
        self.assertEqual([e for _, e, _ in got["last10_xl0_v10r_s7"]], list(range(31, 41)))
        self.assertEqual([e for _, e, _ in got["half2_xl0_v10r_s123"]], list(range(9, 17)))
        share = {r: sum(w for x, _, w in got["half5_refined_no7"] if x == r) for r in avg.RUNS}
        self.assertEqual({r for r, w in share.items() if w}, {avg.run_name("refined", s) for s in (42, 123, 1, 2)})
        self.assertTrue(all(abs(w - 0.25) < 1e-12 for w in share.values() if w))


class Measure(unittest.TestCase):
    def test_it_is_evaluates(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(32, 32, generator=g)
        label = (torch.randn(32, 32, generator=g) > 0).to(torch.uint8)
        label[:, 24:] = ft.IGNORE
        model = SimpleNamespace()
        with mock.patch.object(ft, "decode", lambda *a: (logits, None)):
            got = ft.evaluate(model, SimpleNamespace(val=[(None, label, None)], neg=[(None, label, None)]), 3)
        self.assertEqual(sc.measure(logits, label, True), [got["val_area"][0], got["val_iou"][0]])
        self.assertEqual(sc.measure(logits, label, False), got["neg_area"])


if __name__ == "__main__":
    unittest.main()
