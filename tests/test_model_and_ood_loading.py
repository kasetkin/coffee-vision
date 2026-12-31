"""The checked OOD-artifact loaders, and what config_for_checkpoint reads from a card. Plain unittest. (The
ResNet18 embedding contract went with its code, 2026-10-20; the frozen head's is tests/test_frozen_checkpoint.py.)

    python -m unittest discover -s tests -p 'test_model_and_ood_loading.py'

On real artifacts: the release checkpoint `models/dino3b16_segxl0v10_s123.pt` (ML-51, exp311 on xl0_v10) with its own OOD
reference and probe, ML-6's card (`models/allrigs_dino3b16_segxl0v3_country_s42.json`) for the pools before ML-8, and real bean patches from `coffeecv_dino.reference`. The checkpoint is DVC-tracked and
its ViT-B/16 backbone is not in git, so the tests that need them skip with a reason when either is absent.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path


from coffeecv.class_list import load_classes
from coffeecv.backbones import MODELS_PRETRAINED, SPECS
from coffeecv.config import REPO_ROOT
from coffeecv.dataset import CAPTURES
from coffeecv.infer import (LEGACY_CONFIG_NOTE, config_for_checkpoint, embedding_dim_of, load_model,
                            load_ood_probe, load_ood_reference, probe_path_for, reference_path_for,
                            withheld_classes_for)


DEPLOYED = REPO_ROOT / "models" / "dino3b16_segxl0v10_s123.pt"
# Fitted on the four camera pools before ticket ML-8 (D2) merged them into one: its card still names them.
FOUR_POOLS = REPO_ROOT / "models" / "allrigs_dino3b16_segxl0v3_country_s42.pt"
HAVE_DEPLOYED = (DEPLOYED.exists() and reference_path_for(DEPLOYED).exists() and probe_path_for(DEPLOYED).exists()
                 and (MODELS_PRETRAINED / SPECS["dinov3_vitb16"].weights).exists())


@unittest.skipUnless(HAVE_DEPLOYED, f"{DEPLOYED}, its OOD sidecars or the ViT-B/16 weights are not present")
class TestOodLoaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, _ = config_for_checkpoint(DEPLOYED, None)
        n_classes = len(load_classes(REPO_ROOT / cfg.classes_file).keys)   # its own country list, as webapp.app reads it
        _, cls.head = load_model(DEPLOYED, "dinov3_vitb16", n_classes)
        cls.dim = embedding_dim_of(cls.head)

    def _copy_with(self, tmp: Path, suffix: str, **overrides) -> Path:
        ckpt = tmp / DEPLOYED.name
        if not ckpt.exists():
            shutil.copy2(DEPLOYED, ckpt)
        src = DEPLOYED.with_suffix(suffix)
        data = json.loads(src.read_text())
        data.update(overrides)
        (tmp / src.name).write_text(json.dumps(data))
        return ckpt

    def test_deployed_pairing_loads(self):
        self.assertEqual(embedding_dim_of(self.head), 1536)
        self.assertEqual(load_ood_reference(DEPLOYED, self.dim)["embedding_dim"], 1536)
        self.assertEqual(load_ood_probe(DEPLOYED, embedding_dim=self.dim)["embedding_dim"], 1536)

    def test_width_mismatch_refused(self):
        # A ResNet18 (512-d) reference beside this DINOv3 ViT-B/16 cls_mean model: the artifact's width is
        # not what this head is fed.
        with tempfile.TemporaryDirectory() as d:
            ckpt = self._copy_with(Path(d), ".ood_reference.json", embedding_dim=512)
            with self.assertRaisesRegex(SystemExit, "512-d but this model emits 1536-d"):
                load_ood_reference(ckpt, self.dim)
            ckpt = self._copy_with(Path(d), ".ood_probe.json", embedding_dim=512)
            with self.assertRaisesRegex(SystemExit, "512-d but this model emits 1536-d"):
                load_ood_probe(ckpt, embedding_dim=self.dim)

    def test_other_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt = self._copy_with(Path(d), ".ood_reference.json", checkpoint_sha="0000000000000000")
            with self.assertRaisesRegex(SystemExit, "different checkpoint"):
                load_ood_reference(ckpt, self.dim)

    def test_absent_reference_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "x.pt"
            ckpt.write_bytes(b"")
            self.assertIsNone(load_ood_reference(ckpt, self.dim))


class TestLegacyTrainRigsAlias(unittest.TestCase):
    """Ticket ML-1 (D4) renamed `train_rigs` to `train_capture_dirs`; every card and run config written
    before then still says `train_rigs` (the retired models' cards, the archived experiments' configs).
    config_for_checkpoint must map it, or the key is dropped as unknown and an old model silently resolves
    to the default dirs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def card(self, training_config: dict) -> Path:
        ckpt = self.tmp / "m.pt"
        ckpt.with_suffix(".json").write_text(json.dumps({"training_config": training_config}))
        return ckpt

    def test_old_key_is_read_and_flagged(self):
        dirs = ["data/cropped/cam_sony", "data/cropped/cam_iphone"]
        cfg, source = config_for_checkpoint(self.card({"train_rigs": dirs, "heldout_rig": ""}), None)
        self.assertEqual(list(cfg.train_capture_dirs), dirs)
        self.assertIn(LEGACY_CONFIG_NOTE, source)

    def test_new_key_wins_and_is_not_flagged(self):
        cfg, source = config_for_checkpoint(
            self.card({"train_capture_dirs": ["data/cropped/cam_sony"], "train_rigs": ["x"]}), None)
        self.assertEqual(cfg.train_capture_dirs, ("data/cropped/cam_sony",))
        self.assertNotIn(LEGACY_CONFIG_NOTE, source)

    def test_a_shipped_card_resolves_to_the_pools_it_trained_on(self):
        cfg, _ = config_for_checkpoint(FOUR_POOLS, None)
        self.assertEqual([str(d.relative_to(REPO_ROOT)) for d in cfg.resolve_paths()[0]],
                         [f"data/segcropped/cam_{c}" for c in ("pixel", "sony", "oneplus", "iphone")])
        cfg, _ = config_for_checkpoint(DEPLOYED, None)
        self.assertEqual([str(d.relative_to(REPO_ROOT)) for d in cfg.resolve_paths()[0]], CAPTURES)
        self.assertEqual(CAPTURES, ["data/segcropped/pool"])


class TestRecordedClassIds(unittest.TestCase):
    """Ticket ML-3: a run records `classes_file` as a path, so after classes.txt changed format a pre-ML-3
    run rebuilt at a later commit would read countries where it was fitted on folder ids. A config whose
    recorded class_ids differ from what its class list now reads is refused, naming the commit."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.classes = self.tmp / "classes.txt"

    def config(self, class_ids) -> str:
        path = self.tmp / "config.json"
        path.write_text(json.dumps({"classes_file": str(self.classes), "class_ids": class_ids,
                                    "env": {"git_commit": "abc123"}}))
        return str(path)

    def test_same_classes_load(self):
        self.classes.write_text("001;Ethiopia,Sidamo\n006;Brazil,Cerrado\n")
        cfg, _ = config_for_checkpoint(self.tmp / "unused.pt", self.config(["001", "006"]))
        self.assertEqual(cfg.classes_file, str(self.classes))

    def test_folder_run_on_a_country_list_is_refused(self):
        self.classes.write_text("001;Ethiopia,Sidamo;\n006;Brazil,Cerrado;\n007;Brazil,Cerrado;MonteCristo\n")
        with self.assertRaisesRegex(ValueError, "rebuild it at abc123"):
            config_for_checkpoint(self.tmp / "unused.pt", self.config(["001", "006", "007"]))

    def test_shipped_cards_read_their_frozen_lists(self):
        for card in sorted((REPO_ROOT / "models").glob("*.classes.txt")):
            ckpt = card.with_name(card.name.replace(".classes.txt", ".pt"))
            if ckpt.with_suffix(".json").exists():
                with self.subTest(model=ckpt.name):
                    cfg, _ = config_for_checkpoint(ckpt, None)
                    self.assertEqual(Path(cfg.classes_file), card.resolve())


class TestServingBlock(unittest.TestCase):
    """Ticket ML-40 D14: a shipped classifier can serve with another segmenter than the one it was fitted on. The
    card's `serving` block (segmenter, its sha256, threshold) is applied over `training_config`, which stays the
    record of how the head was fitted; a card without one serves as before."""

    TRAINED = {"crop_method": "segment", "seg_decoder": "models/seg/old.pt", "seg_decoder_sha256": "a" * 64,
               "seg_min_area_frac": 0.028521}
    SERVING = {"seg_decoder": "models/seg/new.pt", "seg_decoder_sha256": "b" * 64, "seg_min_area_frac": 0.01745}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def card(self, **extra) -> Path:
        ckpt = self.tmp / "m.pt"
        ckpt.with_suffix(".json").write_text(json.dumps({"training_config": self.TRAINED, **extra}))
        return ckpt

    def test_a_card_without_one_serves_its_training_segmenter(self):
        cfg, source = config_for_checkpoint(self.card(), None)
        self.assertEqual((cfg.seg_decoder, cfg.seg_decoder_sha256, cfg.seg_min_area_frac),
                         ("models/seg/old.pt", "a" * 64, 0.028521))
        self.assertNotIn("serving", source)

    def test_a_card_with_one_serves_its_segmenter_and_threshold(self):
        cfg, source = config_for_checkpoint(self.card(serving=self.SERVING), None)
        self.assertEqual((cfg.seg_decoder, cfg.seg_decoder_sha256, cfg.seg_min_area_frac),
                         ("models/seg/new.pt", "b" * 64, 0.01745))
        self.assertIn("serving", source)

    def test_the_block_names_only_the_segmenter(self):
        for bad in ({"patch_crop_size": 224}, {"seg_decoder": "models/seg/new.pt"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config_for_checkpoint(self.card(serving=bad), None)

    def test_an_explicit_config_is_not_overridden(self):
        explicit = self.tmp / "config.json"
        explicit.write_text(json.dumps(self.TRAINED))
        cfg, _ = config_for_checkpoint(self.card(serving=self.SERVING), str(explicit))
        self.assertEqual(cfg.seg_decoder, "models/seg/old.pt")


class TestWithheldClasses(unittest.TestCase):
    """Ticket ML-43 D13: a card's `withheld_classes` are classes the head keeps but serving never answers."""

    IDS = ["Ethiopia", "Kenya", "Nicaragua"]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def card(self, **extra) -> Path:
        ckpt = self.tmp / "m.pt"
        ckpt.with_suffix(".json").write_text(json.dumps({"training_config": {}, **extra}))
        return ckpt

    def test_a_card_without_the_key_withholds_nothing(self):
        self.assertEqual(withheld_classes_for(self.card(), self.IDS), frozenset())
        self.assertEqual(withheld_classes_for(FOUR_POOLS, ["unused"]), frozenset())   # a shipped card from before D13

    def test_no_card_withholds_nothing(self):
        self.assertEqual(withheld_classes_for(self.tmp / "none.pt", self.IDS), frozenset())

    def test_the_card_names_them(self):
        self.assertEqual(withheld_classes_for(self.card(withheld_classes=["Nicaragua"]), self.IDS),
                         frozenset({"Nicaragua"}))

    def test_a_class_the_head_lacks_is_refused_at_load(self):
        with self.assertRaisesRegex(ValueError, "Panama"):
            withheld_classes_for(self.card(withheld_classes=["Panama"]), self.IDS)

    def test_withholding_every_class_is_refused(self):
        with self.assertRaisesRegex(ValueError, "every class"):
            withheld_classes_for(self.card(withheld_classes=self.IDS), self.IDS)


class TestPredictionsProvenance(unittest.TestCase):
    """metrics.write_predictions_csv (ticket ML-3): DVC's confusion template reads true_label, pred_label;
    with meta and probabilities each row also says where the patch came from and what the head gave."""

    def test_columns(self):
        import csv

        import numpy as np

        from coffeecv.dataset import PatchMeta
        from coffeecv.geometry import Region
        from coffeecv.metrics import write_predictions_csv

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        keys = ["Ethiopia", "Brazil"]
        meta = [PatchMeta("Brazil", "cam_pixel", "a__cropped.jpg", Region(0, 1, 0, 1), 0.0, 1, "013"),
                PatchMeta("Ethiopia", "cam_sony", "b__cropped.jpg", Region(0, 1, 0, 1), 0.0, 1, "008")]
        probs = np.array([[0.25, 0.75], [0.9, 0.1]], dtype=np.float32)
        write_predictions_csv(tmp / "p.csv", np.array([1, 0]), np.array([1, 0]), keys, meta, probs)
        rows = list(csv.DictReader((tmp / "p.csv").open()))
        self.assertEqual(list(rows[0]), ["true_label", "pred_label", "capture", "photo", "folder_id",
                                         "p_Ethiopia", "p_Brazil"])
        self.assertEqual((rows[0]["true_label"], rows[0]["folder_id"], rows[0]["p_Brazil"]), ("Brazil", "013", "0.75"))
        write_predictions_csv(tmp / "q.csv", np.array([1]), np.array([0]), keys)
        self.assertEqual((tmp / "q.csv").read_text().splitlines(), ["true_label,pred_label", "Brazil,Ethiopia"])


if __name__ == "__main__":
    unittest.main()
