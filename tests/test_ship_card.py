"""The ship card's all-seeds summary (ticket ML-3 P8), against the archived country fits exp261-263."""
import contextlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coffeecv import fit_frozen_head
from coffeecv.archive_experiment import EXPERIMENTS_DIR
from coffeecv.fit_frozen_head import seed_summary


def config(exp: int) -> dict:
    [d] = list(EXPERIMENTS_DIR.glob(f"exp{exp}__*"))
    return json.loads((d / "config.json").read_text())


class TestSeedSummary(unittest.TestCase):
    def test_every_seed_with_mean_and_range(self):
        out = seed_summary(262, [261, 262, 263], config(262))
        self.assertEqual(sorted(out["runs"]), ["s123", "s42", "s7"])
        val = out["val_macro_f1"]
        self.assertAlmostEqual(val["s123"], 0.9790, places=4)
        self.assertAlmostEqual(val["mean"], (val["s42"] + val["s123"] + val["s7"]) / 3)
        self.assertEqual((val["min"], val["max"]), (min(val["s42"], val["s123"], val["s7"]),
                                                     max(val["s42"], val["s123"], val["s7"])))

    def test_refuses_a_list_without_the_shipped_run(self):
        with self.assertRaises(SystemExit):
            seed_summary(262, [261, 263], config(262))

    def test_refuses_a_run_on_another_class_list(self):
        with self.assertRaisesRegex(SystemExit, "class list"):
            seed_summary(262, [258, 262, 263], config(262))


# exp271's own class list: the one frozen beside the head it shipped (infer.classes_path_for), ten countries. The live
# dataset/classes.txt grows with every new country (ML-41's class 019), and ship() rightly refuses a head whose list
# the file no longer matches, so these tests ship exp271 against this list, not the live one.
EXP271_CLASSES = fit_frozen_head.REPO_ROOT / "models" / "dino3b16_segxl0v3_country_aug8_s123.classes.txt"


@contextlib.contextmanager
def exp271_with_its_own_class_list():
    """EXPERIMENTS_DIR patched to a copy of exp270-272 whose exp271 config names a temp copy of its own class list."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        classes = root / "classes.txt"
        shutil.copy2(EXP271_CLASSES, classes)
        for exp in (270, 271, 272):
            [src] = list(EXPERIMENTS_DIR.glob(f"exp{exp}__*"))
            dst = root / "experiments" / src.name
            shutil.copytree(src, dst, symlinks=True)
        [cfg_path] = (root / "experiments").glob("exp271__*/config.json")
        cfg = json.loads(cfg_path.read_text())
        cfg["classes_file"] = str(classes)                  # REPO_ROOT / an absolute path is that path
        cfg_path.write_text(json.dumps(cfg))
        with mock.patch.object(fit_frozen_head, "EXPERIMENTS_DIR", root / "experiments"):
            yield


class TestShipCard(unittest.TestCase):
    def test_the_shipper_writes_the_headline(self):
        # Ticket ML-8: ship() wrote ML-3's comparison as every card's headline; it is the shipper's, as why_this_one.
        with (tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp,   # ship logs repo paths
              exp271_with_its_own_class_list(),
              mock.patch.object(fit_frozen_head, "MODELS_DIR", Path(tmp))):
            fit_frozen_head.ship(271, "t", [270, 271, 272])
            card = json.loads((Path(tmp) / "t.json").read_text())
        self.assertIsNone(card["why_this_one"])
        self.assertIn("headline", card["expected_performance"])
        self.assertIsNone(card["expected_performance"]["headline"])

    def test_the_unaugmented_head_ships_by_its_arm(self):
        # Ticket ML-8 P7's option: an augmented run's other head, named by fit_frozen_head.Arm.
        with (tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp,
              exp271_with_its_own_class_list(),
              mock.patch.object(fit_frozen_head, "MODELS_DIR", Path(tmp))):
            fit_frozen_head.ship(271, "t", [270, 271, 272], fit_frozen_head.Arm.UNAUGMENTED)
            card = json.loads((Path(tmp) / "t.json").read_text())
        self.assertEqual(card["training_config"]["head_augment"], {})
        self.assertIsNone(card["dino"]["augment"])
        self.assertAlmostEqual(card["expected_performance"]["this_run_in_distribution"]["val"]["macro_f1"], 0.9567,
                               places=4)

    def test_withheld_classes_go_on_the_card(self):
        # Ticket ML-43 D13: the head keeps its classes; serving refuses an answer whose top class is withheld.
        with (tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp,
              exp271_with_its_own_class_list(),
              mock.patch.object(fit_frozen_head, "MODELS_DIR", Path(tmp))):
            fit_frozen_head.ship(271, "t", [270, 271, 272], withhold=["Rwanda", "Kenya"])
            fit_frozen_head.ship(271, "u", [270, 271, 272])
            withheld = json.loads((Path(tmp) / "t.json").read_text())["withheld_classes"]
            plain = json.loads((Path(tmp) / "u.json").read_text())
        self.assertEqual(withheld, ["Rwanda", "Kenya"])
        self.assertNotIn("withheld_classes", plain)

    def test_a_withheld_class_the_head_lacks_is_refused_before_anything_is_written(self):
        with (tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp,
              exp271_with_its_own_class_list(),
              mock.patch.object(fit_frozen_head, "MODELS_DIR", Path(tmp))):
            with self.assertRaisesRegex(SystemExit, "Nicaragua"):
                fit_frozen_head.ship(271, "t", [270, 271, 272], withhold=["Nicaragua"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_withholding_every_class_is_refused_as_the_loader_would(self):
        # The card --withhold writes must be one infer.withheld_classes_for loads (the code review, 2026-12-12).
        with (tempfile.TemporaryDirectory(dir=fit_frozen_head.REPO_ROOT / "outputs") as tmp,
              exp271_with_its_own_class_list(),
              mock.patch.object(fit_frozen_head, "MODELS_DIR", Path(tmp))):
            classes = json.loads(next(fit_frozen_head.EXPERIMENTS_DIR.glob("exp271__*/config.json"))
                                 .read_text())["class_ids"]
            with self.assertRaisesRegex(SystemExit, "every class"):
                fit_frozen_head.ship(271, "t", [270, 271, 272], withhold=classes)
            with self.assertRaisesRegex(SystemExit, "twice"):
                fit_frozen_head.ship(271, "t", [270, 271, 272], withhold=["Kenya", "Kenya"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_the_cli_passes_withheld_classes(self):
        with mock.patch.object(fit_frozen_head, "ship") as ship:
            fit_frozen_head.main(["--ship", "271", "--name", "t", "--seed-exps", "270", "271", "272",
                                  "--withhold", "Rwanda", "Kenya"])
        self.assertEqual(ship.call_args.kwargs["withhold"], ["Rwanda", "Kenya"])

    def test_withhold_without_ship_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "--withhold"):
            fit_frozen_head.main(["--withhold", "Rwanda", "--smoke"])

    def test_the_cli_names_the_arms(self):
        with mock.patch.object(fit_frozen_head, "ship") as ship:
            fit_frozen_head.main(["--ship", "271", "--name", "t", "--seed-exps", "270", "271", "272",
                                  "--arm", "unaugmented"])
        self.assertIs(ship.call_args.args[3], fit_frozen_head.Arm.UNAUGMENTED)


if __name__ == "__main__":
    unittest.main()
