"""The average of several seeds' heads (ticket ML-51 D11): coffeecv.dino_classifier and fit_frozen_head --average."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from coffeecv import fit_frozen_head
from coffeecv.dino_classifier import CHECKPOINT_FORMAT, average_frozen_checkpoints
from tests.test_ship_card import exp271_with_its_own_class_list

CLASSES = ["Ethiopia", "Kenya", "Peru"]


def checkpoint(path: Path, seed: int, classes=CLASSES, width: int = 5, **over) -> Path:
    g = torch.Generator().manual_seed(seed)
    torch.save({"format": CHECKPOINT_FORMAT, "backbone": "dinov3_vitb16", "weights": "w.pth", "weights_sha256": "ab",
                "timm_version": "1", "readout": "cls_mean", "class_ids": list(classes), "C": 0.1,
                "head": {"weight": torch.randn(len(classes), width, generator=g),
                         "bias": torch.randn(len(classes), generator=g)}, **over}, path)
    return path


def load(path: Path) -> dict:
    return torch.load(path, weights_only=True)


class TestAverageCheckpoints(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.paths = [checkpoint(self.dir / f"{s}.pt", s) for s in range(3)]

    def test_its_logits_are_the_mean_of_the_heads_logits(self):
        average_frozen_checkpoints(self.paths, self.dir / "avg.pt")
        x = torch.randn(7, 5, generator=torch.Generator().manual_seed(9))
        logits = [x @ c["head"]["weight"].T + c["head"]["bias"] for c in map(load, [*self.paths, self.dir / "avg.pt"])]
        np.testing.assert_allclose(logits[-1], torch.stack(logits[:-1]).mean(0), atol=1e-6)

    def test_everything_but_the_head_is_the_members_and_so_is_its_type(self):
        average_frozen_checkpoints(self.paths, self.dir / "avg.pt")
        avg, one = load(self.dir / "avg.pt"), load(self.paths[0])
        self.assertEqual({k: v for k, v in avg.items() if k != "head"}, {k: v for k, v in one.items() if k != "head"})
        self.assertEqual({k: (v.shape, v.dtype) for k, v in avg["head"].items()},
                         {k: (v.shape, v.dtype) for k, v in one["head"].items()})

    def test_heads_that_do_not_belong_together_are_refused_and_nothing_is_written(self):
        for over in ({"C": 1.0}, {"readout": "cls"}, {"weights_sha256": "cd"}, {"classes": CLASSES[::-1]}, {"width": 4}):
            with self.subTest(over), self.assertRaises(ValueError):
                average_frozen_checkpoints([*self.paths, checkpoint(self.dir / "odd.pt", 5, **over)], self.dir / "avg.pt")
        with self.assertRaises(ValueError):
            average_frozen_checkpoints(self.paths[:1], self.dir / "avg.pt")
        self.assertFalse((self.dir / "avg.pt").exists())


@contextlib.contextmanager
def runs_with_heads():
    """exp270-272's archive, each run_dir a temp folder with a made-up head for its class list; yields the models dir."""
    with (exp271_with_its_own_class_list(),
          tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp):   # ship logs repo paths
        root = Path(tmp)
        for i, exp in enumerate((270, 271, 272)):
            [p] = fit_frozen_head.EXPERIMENTS_DIR.glob(f"exp{exp}__*/config.json")
            cfg = json.loads(p.read_text())
            run = root / f"run{exp}"
            run.mkdir()
            checkpoint(run / "model.pt", i, cfg["class_ids"])
            checkpoint(run / "model_unaugmented.pt", 10 + i, cfg["class_ids"])
            cfg["dino"]["run_dir"] = str(run)
            p.write_text(json.dumps(cfg))
        (root / "models").mkdir()
        with mock.patch.object(fit_frozen_head, "MODELS_DIR", root / "models"):
            yield root / "models"


def edit_config(exp: int, change) -> None:
    [p] = fit_frozen_head.EXPERIMENTS_DIR.glob(f"exp{exp}__*/config.json")
    cfg = json.loads(p.read_text())
    change(cfg)
    p.write_text(json.dumps(cfg))


class TestShipAverage(unittest.TestCase):
    def test_the_average_ships_with_a_card_that_says_so(self):
        with runs_with_heads() as models:
            fit_frozen_head.ship(271, "avg", [270, 271, 272], average=True)
            card = json.loads((models / "avg.json").read_text())
            heads = [load(models.parent / f"run{e}" / "model.pt")["head"]["weight"] for e in (270, 271, 272)]
            torch.testing.assert_close(load(models / "avg.pt")["head"]["weight"], torch.stack(heads).mean(0))
        self.assertEqual([r.split("__")[0] for r in card["average"]["runs"]], ["exp270", "exp271", "exp272"])
        self.assertEqual((card["average"]["split_seed"], card["training_config"]["seed"]), (123, 123))
        self.assertIn("average of 3", card["model"])
        self.assertIsNone(card["expected_performance"]["this_run_in_distribution"])     # one member's, not its own
        self.assertIn("s42", card["expected_performance"]["all_seeds_in_distribution"]["runs"])

    def test_one_run_ships_as_before(self):
        with runs_with_heads() as models:
            fit_frozen_head.ship(271, "one", [270, 271, 272])
            card = json.loads((models / "one.json").read_text())
            self.assertEqual((models / "one.pt").read_bytes(), (models.parent / "run271" / "model.pt").read_bytes())
        self.assertNotIn("average", card)
        self.assertIsNotNone(card["expected_performance"]["this_run_in_distribution"])

    def test_the_unaugmented_heads_average_by_their_arm(self):
        with runs_with_heads() as models:
            fit_frozen_head.ship(271, "u", [270, 271, 272], fit_frozen_head.Arm.UNAUGMENTED, average=True)
            heads = [load(models.parent / f"run{e}" / "model_unaugmented.pt")["head"]["bias"] for e in (270, 271, 272)]
            torch.testing.assert_close(load(models / "u.pt")["head"]["bias"], torch.stack(heads).mean(0))

    def test_runs_that_differ_in_more_than_the_seed_are_refused_before_anything_is_written(self):
        def pool(c): c["train_capture_dirs"] = ["outputs/other/pool"]
        def segmenter(c): c["seg_decoder"] = "models/seg/other.pt"
        def data(c): c["env"]["git_commit"] = "HEAD"                   # today's pool, not exp270-272's
        def views(c): c["dino"]["augment"]["views"] = 2
        for change in (pool, segmenter, data, views):
            with self.subTest(change.__name__), runs_with_heads() as models:
                edit_config(272, change)
                with self.assertRaisesRegex(SystemExit, "exp272"):
                    fit_frozen_head.ship(271, "avg", [270, 271, 272], average=True)
                self.assertEqual(list(models.iterdir()), [])

    def test_a_missing_head_is_refused_before_anything_is_written(self):
        with runs_with_heads() as models:
            (models.parent / "run270" / "model.pt").unlink()
            with self.assertRaisesRegex(SystemExit, "exp270"):
                fit_frozen_head.ship(271, "avg", [270, 271, 272], average=True)
            self.assertEqual(list(models.iterdir()), [])

    def test_the_cli_passes_it_and_refuses_it_alone(self):
        with mock.patch.object(fit_frozen_head, "ship") as ship:
            fit_frozen_head.main(["--ship", "271", "--name", "t", "--seed-exps", "270", "271", "--average"])
            fit_frozen_head.main(["--ship", "271", "--name", "t", "--seed-exps", "270", "271"])
        self.assertEqual([c.kwargs["average"] for c in ship.call_args_list], [True, False])
        with self.assertRaisesRegex(SystemExit, "--average"):
            fit_frozen_head.main(["--average", "--smoke"])
        with self.assertRaisesRegex(SystemExit, "--seed-exps"):
            fit_frozen_head.main(["--ship", "271", "--name", "t", "--average"])


if __name__ == "__main__":
    unittest.main()
