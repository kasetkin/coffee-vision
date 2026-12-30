"""The P5 fine-tune's geometry and loss (ticket ML-2 D7, plan §8): the training path (cached fp16 embedding ->
decoder -> logits in the encoder's frame) gives the mask serving gives, the box prompt matches serving's, labels sit
in the frame the way SamPad pads the image, the loss and IoU behave on empty negatives, the params block is checked
key by key, and a fine-tuned decoder refuses other base weights. ML-5 P4: the frame follows the base weights'
variant (512 for L0, 1024 for XL0). ML-5 P8: roles come from a labelling session's splits, and point prompts
drawn from the error region decode as the review page's redraw does. ML-6 P5 (D12): training samples are
augmented by albumentations as they are drawn, the label moving with the photo, and nothing is stored. Plain
unittest.

    python -m unittest tests.test_seg_finetune -v

The tests that need L0 weights skip on a clone without them (models_pretrained/verify.py, dvc pull).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from PIL import Image

from coffeecv import seg_finetune as ft
from coffeecv.backbones import MODELS_PRETRAINED
from coffeecv.config import PARAMS_FILE, REPO_ROOT, RunConfig
from coffeecv.repo_files import sha256_file
from coffeecv.sam_loader import L0_WEIGHTS, weights_for

from tests._tiers import real_data

HAVE_L0 = (MODELS_PRETRAINED / L0_WEIGHTS).exists()
SKIP_L0 = "EfficientViT-SAM-L0 weights missing -- run models_pretrained/verify.py / dvc pull"
XL0_WEIGHTS = weights_for("xl0")
HAVE_XL0 = (MODELS_PRETRAINED / XL0_WEIGHTS).exists()
SKIP_XL0 = "EfficientViT-SAM-XL0 weights missing -- dvc pull"
F = 512                                   # a frame for the loss tests; any size works

# Since ML-19 P6 the module reads each record's canonical photo (coffeecv.canonical_store, tested on its own in
# tests/test_canonical_store.py); these toy photos are read as they are, their sha256 still checked.
def _toy_load(path, sha256=None):
    from coffeecv.repo_files import sha256_file as _sha
    full = REPO_ROOT / path
    if sha256 is not None and _sha(full) != sha256:
        raise ValueError(f"{path}: sha256 differs from the record")
    return np.array(Image.open(full).convert("RGB"))


_LOAD_PATCH = mock.patch.object(ft, "load_for_record", _toy_load)


def setUpModule():
    _LOAD_PATCH.start()


def tearDownModule():
    _LOAD_PATCH.stop()



def pile_photo(h: int = 600, w: int = 900) -> np.ndarray:
    """A non-square image with a textured blob on a flat background: something SAM segments."""
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), (200, 205, 210), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    blob = ((yy - h * 0.55) / (h * 0.3)) ** 2 + ((xx - w * 0.45) / (w * 0.25)) ** 2 < 1
    tex = np.kron(rng.integers(40, 140, (h // 12 + 1, w // 12 + 1, 1)), np.ones((12, 12, 3)))[:h, :w]
    img[blob] = tex[blob].astype(np.uint8)
    return img


class Geometry(unittest.TestCase):
    def test_label_frame_pads_bottom_right(self):
        mask = np.ones((300, 600), bool)
        for frame, rows in ((512, 256), (1024, 512)):
            lab = ft.label_in_frame(mask, frame)
            self.assertEqual(lab.shape, (frame, frame))
            self.assertTrue((lab[:rows, :] == 1).all())
            self.assertTrue((lab[rows:, :] == ft.IGNORE).all())


class Loss(unittest.TestCase):
    P = ft.FtParams(weights=L0_WEIGHTS)

    def test_empty_label_and_empty_prediction_have_iou_one(self):
        self.assertEqual(float(ft.hard_iou(torch.zeros(5, dtype=bool), torch.zeros(5, dtype=bool))), 1.0)

    def test_padding_is_ignored(self):
        lab = torch.full((F, F), ft.IGNORE, dtype=torch.uint8)
        lab[:100] = 0
        good = torch.full((F, F), -20.0)
        good[100:] = 20.0                                    # wrong only on the padding
        ls = ft.losses(good, torch.tensor(1.0), lab, self.P)
        self.assertLess(float(ls["total"]), 1e-3)

    def test_wrong_prediction_costs_more(self):
        lab = torch.zeros((F, F), dtype=torch.uint8)
        lab[:200] = 1
        right = torch.where(lab == 1, 10.0, -10.0)
        self.assertLess(float(ft.losses(right, torch.tensor(1.0), lab, self.P)["total"]),
                        float(ft.losses(-right, torch.tensor(0.0), lab, self.P)["total"]))


def label_csv(rows: list[tuple[str, str]]) -> str:
    """A session's labels.csv with one photo per (status, split)."""
    head = "id,path,photo_sha256,source,split,status,round,mask,mask_sha256,include,exclude,reason\n"
    return head + "".join(f"p{i},dataset/x/p{i}.jpg,{i:064x},pool,{split},{status},,m{i}.png,{i:064x},,,\n"
                          for i, (status, split) in enumerate(rows))


def toy_dataset(rows: list[tuple[str, str]], splits: dict[int, str] | None = None) -> list[dict]:
    """seg_dataset.yaml's entries for `label_csv`'s photos, each in its row's split unless `splits` {i: split} moves it."""
    return [{"path": f"dataset/x/p{i}.jpg", "sha256": f"{i:064x}", "source": "pool",
             "split": (splits or {}).get(i, split), "group": f"p{i}"} for i, (_, split) in enumerate(rows)]


class Roles(unittest.TestCase):
    """ML-5 D8, D14: training positives train, validation positives and negatives only choose the checkpoint."""

    def rows(self, rows, dataset=None):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s").mkdir()
            (Path(tmp) / "s" / "labels.csv").write_text(label_csv(rows))
            with mock.patch.object(ft, "LABELS_ROOT", Path(tmp)):
                return ft.label_rows("s", toy_dataset(rows) if dataset is None else dataset)

    def test_roles_follow_status_and_split_and_drops_are_left_out(self):
        got = self.rows([("accepted", "train"), ("accepted", "validation"), ("negative", "train"),
                         ("negative", "validation"), ("dropped", "train")])
        self.assertEqual([r["role"] for r in got], ["train", "val", "neg_train", "neg_select"])

    def test_pending_or_test_photos_are_refused(self):
        with self.assertRaisesRegex(ValueError, "pending"):
            self.rows([("accepted", "train"), ("pending", "train")])
        with self.assertRaisesRegex(ValueError, "outside training and validation"):
            self.rows([("accepted", "test")])

    def test_a_row_whose_photo_the_dataset_puts_in_test_is_refused_by_name(self):
        """ML-40 R2, D11: the dataset's split, by the photo's sha256, not the row's own column."""
        rows = [("accepted", "train"), ("negative", "validation"), ("accepted", "validation")]
        for i in range(3):
            with self.subTest(moved=i), self.assertRaisesRegex(ValueError, f"in test: dataset/x/p{i}.jpg"):
                self.rows(rows, toy_dataset(rows, {i: "test"}))

    def test_a_row_the_dataset_no_longer_lists_reads_as_before(self):
        rows = [("accepted", "train"), ("accepted", "validation")]
        self.assertEqual([r["role"] for r in self.rows(rows, toy_dataset(rows)[:1])], ["train", "val"])


def toy_rows(tmp: Path, specs) -> list[dict]:
    """labels.csv-like rows (with roles) for synthetic photos written under `tmp`: one per (role, h, w); a
    positive's label is its textured blob, a negative's is empty."""
    rows = []
    for i, (role, h, w) in enumerate(specs):
        rgb = pile_photo(h, w)
        mask = (rgb != rgb[0, 0]).any(axis=2) if not role.startswith("neg") else np.zeros((h, w), bool)
        Image.fromarray(rgb).save(tmp / f"{i}.png")
        Image.fromarray(mask).save(tmp / f"{i}_mask.png")
        rows.append({"id": str(i), "source": "toy", "split": "toy", "role": role,
                     "path": str((tmp / f"{i}.png").relative_to(REPO_ROOT)),
                     "photo_sha256": sha256_file(tmp / f"{i}.png"),
                     "mask": str((tmp / f"{i}_mask.png").relative_to(REPO_ROOT)), "mask_sha256": "toy"})
    return rows


def one(transform: str, **args) -> list[dict]:
    """An augment spec of one transform, always applied."""
    return [{"transform": transform, "p": 1.0, "args": args}]


class Augment(unittest.TestCase):
    """ML-6 D12, D16: seg_ft.augment, built by name from albumentations; a spatial transform moves the label with
    the photo, a pixel transform leaves it be, and a warp's exposed border is ignored."""

    def setUp(self):
        self.rgb = pile_photo(300, 400)
        self.label = np.zeros((300, 400), np.uint8)
        self.label[50:120, 30:200] = 1

    def test_a_forced_horizontal_flip_flips_photo_and_label_alike(self):
        rgb, label = ft.build_augment(one("HorizontalFlip"), seed=0)(self.rgb, self.label)
        np.testing.assert_array_equal(rgb, np.fliplr(self.rgb))
        np.testing.assert_array_equal(label, np.fliplr(self.label))

    def test_a_pixel_transform_changes_the_photo_and_not_the_label(self):
        rgb, label = ft.build_augment(one("RandomBrightnessContrast", brightness_limit=[0.3, 0.3],
                                          contrast_limit=0), seed=0)(self.rgb, self.label)
        self.assertFalse(np.array_equal(rgb, self.rgb))
        np.testing.assert_array_equal(label, self.label)

    def test_a_warps_exposed_border_is_ignored_in_the_label_and_by_the_loss(self):
        aug = ft.build_augment(one("Affine", rotate=[15, 15], border_mode=0, fill=0, fill_mask=ft.IGNORE), seed=0)
        rgb, label = aug(self.rgb, self.label)
        self.assertEqual(label[0, 0], ft.IGNORE)
        self.assertEqual(set(np.unique(label)), {0, 1, ft.IGNORE})
        lab = torch.from_numpy(ft.pad_label(label, 512))
        good = torch.where(lab == 1, 20.0, -20.0)
        good[lab == ft.IGNORE] = 20.0                        # wrong only where the label is ignored
        self.assertLess(float(ft.losses(good, torch.tensor(1.0), lab, Loss.P)["total"]), 1e-3)

    def test_params_yamls_pipeline_builds(self):
        p = ft.FtParams.from_config(RunConfig.from_params_yaml())
        rgb, label = ft.build_augment(p.augment, seed=0)(self.rgb, self.label)
        self.assertEqual((rgb.shape, label.shape), (self.rgb.shape, self.label.shape))

    def test_an_unknown_transform_or_a_warp_that_fills_the_label_is_refused(self):
        for spec in (one("NoSuchTransform"), one("Affine", rotate=[15, 15], fill_mask=0), one("Affine", rotate=15)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                ft.FtParams.from_config(RunConfig(seg_ft={"weights": XL0_WEIGHTS, "augment": spec}))


class BuiltAsBefore(unittest.TestCase):
    """ML-8 P2 (R7): XL0-v3's pipeline builds through coffeecv.augment's strict builder exactly as through the
    builder it trained with (seg_finetune at BEFORE_P2): the same transforms with the same arguments, and the seeded
    stream gives byte-identical photo and label on three photos. The pipeline is the one its card records: since
    ADR 0027, params.yaml's seg_ft.augment is the next fine-tune's."""
    BEFORE_P2 = "e736c2b"

    @classmethod
    def setUpClass(cls):
        src = subprocess.check_output(["git", "show", f"{cls.BEFORE_P2}:coffeecv/seg_finetune.py"], cwd=REPO_ROOT)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        path = Path(cls.tmp.name) / "seg_finetune_before_p2.py"
        path.write_bytes(src)
        spec = importlib.util.spec_from_file_location("seg_finetune_before_p2", path)
        cls.old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.old                       # dataclasses look their module up there
        cls.addClassCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(cls.old)
        cls.spec = json.loads((REPO_ROOT / "models" / "seg" / "xl0_v3.json").read_text())["seg_ft"]["augment"]

    def test_the_same_transforms_with_the_same_arguments(self):
        from coffeecv.augment import albumentations
        A = albumentations()
        old = A.to_dict(A.Compose([self.old._transform(A, t) for t in self.spec], seed=0, strict=True))
        new = A.to_dict(ft.compose_augment(self.spec, seed=0))
        self.assertEqual(len(new["transform"]["transforms"]), 9)
        self.assertEqual(old, new)

    def test_the_seeded_stream_is_byte_identical(self):
        photos = [(pile_photo(300, 400), (40, 60, 150, 260)), (pile_photo(512, 384), (100, 30, 400, 300)),
                  (pile_photo(250, 250), (0, 0, 120, 250))]
        for seed in (123, 7):
            a, b = self.old.build_augment(self.spec, seed), ft.build_augment(self.spec, seed)
            for i, (rgb, (y0, x0, y1, x1)) in enumerate(photos * 3):
                label = np.zeros(rgb.shape[:2], np.uint8)
                label[y0:y1, x0:x1] = 1
                (ra, la), (rb, lb) = a(rgb, label), b(rgb, label)
                with self.subTest(seed=seed, draw=i):
                    self.assertEqual((ra.tobytes(), la.tobytes()), (rb.tobytes(), lb.tobytes()))


class Stream(unittest.TestCase):
    """ML-6 D12: an epoch's batches are drawn and augmented as training goes; one seed gives one stream."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=REPO_ROOT)
        cls.addClassCleanup(cls.tmp.cleanup)
        rows = toy_rows(Path(cls.tmp.name), [("train", 300, 400), ("train", 200, 300), ("train", 400, 300),
                                             ("neg_train", 300, 300), ("val", 300, 400)])
        cls.data, cls.rows = ft.TrainSet(rows, 256), rows
        cls.p = ft.FtParams.from_config(RunConfig.from_params_yaml())
        cls.p = ft.FtParams(**{**ft.asdict(cls.p), "batch_size": 2})

    def stream(self, seed: int) -> list[tuple]:
        rng = np.random.default_rng(seed)
        aug = ft.build_augment(self.p.augment, seed)
        return [(rgb.tobytes(), label.tobytes(), with_points)
                for _ in range(2) for samples, with_points in ft.epoch_batches(self.data, self.p, rng, aug)
                for rgb, label, box in samples]

    def test_the_training_roles_are_held_at_the_frame(self):
        self.assertEqual((len(self.data.pos), len(self.data.neg)), (3, 1))
        rgb, label, box = self.data.sample(self.data.pos[0], aug=None)
        self.assertEqual((rgb.shape, label.shape), ((192, 256, 3), (256, 256)))
        self.assertTrue((label[192:] == ft.IGNORE).all())
        np.testing.assert_allclose(box[0].numpy(), ft.whole_box(300, 400))

    def test_a_training_frame_is_servings_resize_within_float16s_rounding(self):
        # ML-40 D8: held in float16 (analysis/ml40/p4_precision.txt), handed out as float32 in [0, 1]; serving's
        # model_io.sam_resize is the reference. float16's spacing in [0.5, 1) is 2^-11, so it rounds by 2^-12 at most.
        from coffeecv import model_io
        rgb, _, _ = self.data.sample(self.data.pos[0], aug=None)
        serving = model_io.sam_resize(ft.load_pair(self.rows[0])[0], 256)
        self.assertEqual((rgb.dtype, rgb.shape), (np.float32, serving.shape))
        self.assertLessEqual(float(np.abs(rgb - serving).max()), 2.0 ** -12)
        self.assertGreater(float(np.abs(rgb * 255 - np.rint(rgb * 255)).max()), 0.1)   # not 8-bit steps

    def test_a_training_frame_reaches_the_encoder_as_servings_input_within_float16s_rounding(self):
        # The encoder's input port: the frame scaled by SAM's mean and std and padded with zeros at the bottom and
        # right, as model_io.sam_input builds serving's; float16's 2^-12 over SAM's smallest std, 57.12 / 255.
        from coffeecv import model_io
        rgb, _, _ = self.data.sample(self.data.pos[0], aug=None)
        serving, _ = model_io.sam_input(ft.load_pair(self.rows[0])[0], 256)
        x = ft.frame_input(rgb, 256)
        self.assertEqual((x.dtype, x.shape), (np.float32, serving.shape))
        np.testing.assert_array_equal(x[..., 192:, :], 0)
        self.assertLessEqual(float(np.abs(x - serving).max()), 2.0 ** -12 / (57.12 / 255) * 1.001)

    def test_a_transform_that_changes_the_photos_shape_is_refused(self):
        aug = ft.build_augment(one("Transpose"), seed=0)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.data.sample(self.data.pos[0], aug)

    def test_one_seed_gives_one_stream_and_another_seed_another(self):
        a, b, c = self.stream(5), self.stream(5), self.stream(6)
        self.assertEqual(len(a), 2 * 3 * 2)                  # 2 epochs x 3 steps x (1 positive + 1 negative)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class Points(unittest.TestCase):
    """D15: points come from the error region of the box-only prediction, labelled by the label there."""

    def test_points_sit_on_errors_with_the_labels_class(self):
        lab = torch.full((F, F), ft.IGNORE, dtype=torch.uint8)
        lab[:256] = 0
        lab[:100, :100] = 1                                   # bean the prediction misses
        logits = torch.full((F, F), -5.0)
        logits[200:300, 300:400] = 5.0                        # predicted bean: 200-255 wrong, 256+ is padding
        coords, labels = ft.error_points(logits, lab, 200, np.random.default_rng(0))
        self.assertEqual((tuple(coords.shape), tuple(labels.shape)), ((1, 200, 2), (1, 200)))
        xy = (coords[0].numpy() * F / ft.PROMPT_FRAME - 0.5).round().astype(int)
        for (x, y), c in zip(xy, labels[0].tolist()):
            if c == 1:
                self.assertTrue(x < 100 and y < 100)
            else:
                self.assertTrue(200 <= y < 256 and 300 <= x < 400)
        self.assertEqual(set(labels[0].tolist()), {0, 1})

    def test_no_error_no_points(self):
        lab = torch.zeros((F, F), dtype=torch.uint8)
        self.assertIsNone(ft.error_points(torch.full((F, F), -5.0), lab, 3, np.random.default_rng(0)))

    def test_frame_to_prompt_scales_pixel_centres(self):
        np.testing.assert_allclose(ft.frame_to_prompt([[0, 511]], 512), [[1.0, 1023.0]])
        np.testing.assert_allclose(ft.frame_to_prompt([[0, 1023]], 1024), [[0.5, 1023.5]])


class SelectionScore(unittest.TestCase):
    PHOTOS = {"val_area": [0.3, 0.2, 0.005, 0.0], "val_iou": [1.0, 0.8, 0.9, 0.0], "neg_area": [0.0, 0.005, 0.4]}

    def score(self, t: float, beta: float) -> dict:
        return ft.selection_score(self.PHOTOS, t, beta)

    def test_by_hand(self):
        # At 1%: TP 1.8 (the 0.5% mask is none), FN 2.2, one negative masked.
        got = self.score(0.01, 2.0)
        self.assertAlmostEqual(got["score"], 5 * 1.8 / (5 * 1.8 + 4 * 2.2 + 1))
        self.assertEqual((got["val_no_mask"], round(got["neg_select_empty"], 6)), (2, round(2 / 3, 6)))
        self.assertAlmostEqual(got["val_miou"], 0.675)

    def test_at_threshold_0_any_pixel_is_a_mask_and_an_empty_mask_is_right(self):
        got = self.score(0.0, 1.0)
        self.assertAlmostEqual(got["score"], 2 * 2.7 / (2 * 2.7 + 1.3 + 2))
        self.assertEqual((got["val_no_mask"], round(got["neg_select_empty"], 6)), (1, round(1 / 3, 6)))
        clean = ft.selection_score({"val_area": [0.2], "val_iou": [1.0], "neg_area": [0.0]}, 0.0, 2.0)
        self.assertEqual((clean["score"], clean["neg_select_empty"]), (1.0, 1.0))

    def test_beta_over_1_makes_a_lost_positive_cost_more_than_a_masked_negative(self):
        full = {"val_area": [0.2] * 10, "val_iou": [1.0] * 10, "neg_area": [0.0] * 5}
        lost = {**full, "val_area": [0.0] + [0.2] * 9, "val_iou": [0.0] + [1.0] * 9}
        masked = {**full, "neg_area": [0.4] + [0.0] * 4}
        for beta, worse in ((2.0, lost), (0.5, masked)):
            other = masked if worse is lost else lost
            self.assertLess(ft.selection_score(worse, 0.01, beta)["score"], ft.selection_score(other, 0.01, beta)["score"])

    def test_nothing_found_scores_0(self):
        self.assertEqual(ft.selection_score({"val_area": [0.0], "val_iou": [0.0], "neg_area": []}, 0.01, 2.0)["score"], 0)


class Params(unittest.TestCase):
    def test_unknown_key_is_an_error(self):
        with self.assertRaises(ValueError):
            ft.FtParams.from_config(RunConfig(seg_ft={"lr": 1e-4, "lrr": 1}))
        with self.assertRaises(ValueError):
            ft.FtParams.from_config(RunConfig(seg_ft={"weights": XL0_WEIGHTS, "views": ["id", "hflip"]}))
        with self.assertRaisesRegex(ValueError, "point_share"):
            ft.FtParams.from_config(RunConfig(seg_ft={"weights": XL0_WEIGHTS, "point_share": 1.5}))
        with self.assertRaisesRegex(ValueError, "select_beta"):
            ft.FtParams.from_config(RunConfig(seg_ft={"weights": XL0_WEIGHTS, "select_beta": 0}))

    def test_base_weights_are_params_yamls_and_name_a_variant(self):
        with self.assertRaisesRegex(ValueError, "seg_ft.weights"):
            ft.FtParams.from_config(RunConfig(seg_ft={}))
        self.assertEqual(ft.FtParams.from_config(RunConfig(seg_ft={"weights": XL0_WEIGHTS})).weights, XL0_WEIGHTS)
        with self.assertRaisesRegex(ValueError, "variant"):
            ft.FtParams.from_config(RunConfig(seg_ft={"weights": "efficientvit_sam/other.pt"}))

    def test_output_index(self):
        self.assertEqual([ft.output_index(s) for s in ("single", "multi1", "multi3")], [0, 1, 3])
        with self.assertRaises(ValueError):
            ft.output_index("best_iou")


@unittest.skipUnless(HAVE_L0, SKIP_L0)
class ServingParity(unittest.TestCase):
    WEIGHTS = L0_WEIGHTS

    @classmethod
    def setUpClass(cls):
        from coffeecv.segment_beans import BeanSegmenter, SegParams
        cls.seg = BeanSegmenter(SegParams(mask_select="multi3", prompt="box", weights=cls.WEIGHTS))
        cls.rgb = pile_photo()

    def test_box_matches_the_serving_prompt(self):
        pr = self.seg.predictor
        pr.original_size = self.rgb.shape[:2]
        pr.input_size = ft.frame_size(*self.rgb.shape[:2], ft.PROMPT_FRAME)
        h, w = self.rgb.shape[:2]
        serving = pr.apply_boxes_torch(torch.tensor([[0, 0, w - 1, h - 1]], dtype=torch.float))[0].numpy()
        np.testing.assert_allclose(ft.whole_box(h, w), serving, atol=1e-4)

    def test_training_path_gives_the_serving_mask(self):
        model = self.seg.model
        serving = self.seg.predict_mask(self.rgb)
        with torch.no_grad():
            emb = model.image_encoder(model.transform(self.rgb).unsqueeze(0)).half().float()
            logits, _ = ft.decode(model, emb, torch.from_numpy(ft.whole_box(*self.rgb.shape[:2]))[None], 3)
        frame = ft.encoder_frame(model)
        self.assertEqual(tuple(logits.shape), (frame, frame))
        lab = torch.from_numpy(ft.label_in_frame(serving, frame))
        valid = lab != ft.IGNORE
        self.assertGreater(float(ft.hard_iou(logits[valid] > 0, lab[valid] == 1)), 0.98)

    def test_points_decode_as_the_review_pages_redraw(self):
        """Box plus an include and an exclude point, through multi3 (D23): the training path's mask is the one
        segment_beans.decode_points (the review page's redraw) draws from the same points."""
        model, h, w = self.seg.model, *self.rgb.shape[:2]
        frame = ft.encoder_frame(model)
        fh, fw = ft.frame_size(h, w, frame)
        in_xy, ex_xy = (0.45 * fw, 0.55 * fh), (0.05 * fw, 0.05 * fh)
        to_frac = [((x + 0.5) * max(h, w) / frame / (w - 1), (y + 0.5) * max(h, w) / frame / (h - 1))
                   for x, y in (in_xy, ex_xy)]
        self.seg.predict_mask(self.rgb)
        serving, _ = self.seg.decode_points([to_frac[0]], [to_frac[1]], "multi3")
        with torch.no_grad():
            emb = model.image_encoder(model.transform(self.rgb).unsqueeze(0)).half().float()
            points = (torch.from_numpy(ft.frame_to_prompt([in_xy, ex_xy], frame))[None], torch.tensor([[1, 0]]))
            logits, _ = ft.decode(model, emb, torch.from_numpy(ft.whole_box(h, w))[None], 3, points)
        lab = torch.from_numpy(ft.label_in_frame(serving, frame))
        valid = lab != ft.IGNORE
        self.assertGreater(float(ft.hard_iou(logits[valid] > 0, lab[valid] == 1)), 0.98)

    def test_decoder_from_other_weights_is_refused(self):
        from coffeecv.segment_beans import load_decoder
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            f = Path(tmp) / "d.pt"
            torch.save({"mask_decoder": self.seg.model.mask_decoder.state_dict(), "base_weights_sha256": "0" * 64}, f)
            with self.assertRaises(ValueError):
                load_decoder(self.seg.model, str(f.relative_to(REPO_ROOT)), self.seg.weights_sha256)



@real_data
@unittest.skipUnless(HAVE_XL0, SKIP_XL0)
class ServingParityXL0(ServingParity):
    """The same three checks on XL0, whose encoder (and so the training frame) is 1024 px."""
    WEIGHTS = XL0_WEIGHTS

    def test_frame_is_1024(self):
        self.assertEqual(ft.encoder_frame(self.seg.model), 1024)


class DvcStagesReadTheBaseWeights(unittest.TestCase):
    """dvc.yaml's predict stage (seg_ml19_predict@<name>) depends on models_pretrained/${seg_ft.weights}, the file
    seg_finetune builds from, resolved by DVC itself (ticket ML-5 P4, P8), so that a decoder's base is one edit of
    params.yaml. The fine-tune stages this also checked were removed by ticket OPS-38; the next one is checked here
    when it is written."""

    def test_the_interpolated_dependency_is_the_file_seg_finetune_builds_from(self):
        from dvc.repo import Repo
        weights = ft.FtParams.from_config(RunConfig.from_params_yaml()).weights
        with Repo(str(REPO_ROOT)) as repo:
            stage = repo.stage.collect("seg_ml19_predict@xl0_v7r_s123")[0]
            pretrained = [d.def_path for d in stage.deps if d.def_path.startswith("models_pretrained/")]
            self.assertEqual(pretrained, [f"models_pretrained/{weights}"])
            self.assertTrue(stage.cmd.startswith("python -m coffeecv.seg_predict "))


class LearningRateArgument(unittest.TestCase):
    """Ticket ML-9 D8: `--lr` overrides params.yaml's seg_ft.lr for one run, so a second candidate differs from
    XL0-v4 in the rate alone without changing the params XL0-v4's stage depends on; the card's seg_ft is the run's."""

    def run_main(self, extra: list[str]) -> ft.FtParams:
        """main() with training stubbed out: the FtParams train got, checked against those the card records."""
        got = {}

        def train(seed, cfg, p, rows, name, init=None, device=None):
            got["train"], got["device"] = p, device
            return {"best": {"epoch": 1, "score": 0.5}}

        def write_model(res, cfg, p, labels, name):
            got["card"] = asdict(p)
            return REPO_ROOT / "models" / "seg" / f"{name}.pt"

        with (mock.patch.object(ft, "label_rows", lambda session: []),
              mock.patch.object(ft, "label_set", lambda session, rows: {}),
              mock.patch.object(ft, "train", train), mock.patch.object(ft, "write_model", write_model),
              mock.patch.object(ft, "RESUME_ROOT", REPO_ROOT / "outputs" / "no_such_dir"),
              mock.patch.object(ft.torch, "set_num_threads"), mock.patch("builtins.print")):
            ft.main(["train", "--labels", "toy", "--seed", "123", "--name", "toy", "--threads", "1", *extra])
        self.assertEqual(got["card"], asdict(got["train"]))
        self.assertEqual(got["device"], "cpu")          # the card is opt-in (ML-46 D2)
        return got["train"]

    def test_without_it_the_rate_is_params_yamls(self):
        self.assertEqual(self.run_main([]).lr, ft.FtParams.from_config(RunConfig.from_params_yaml()).lr)

    def test_it_changes_the_rate_and_nothing_else(self):
        base = ft.FtParams.from_config(RunConfig.from_params_yaml())
        self.assertEqual(self.run_main(["--lr", "3e-5"]), replace(base, lr=3e-5))

    def test_a_rate_that_is_not_positive_is_refused(self):
        for bad in ("0", "-1e-4"):
            with self.subTest(bad), self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                self.run_main(["--lr", bad])


class EntryPointAtToyScale:
    """`python -m coffeecv.seg_finetune train --labels toy --seed 42 --name toy_s42`, the DVC stage's command,
    through main() and a params.yaml that is the repo's with seg_ft at toy scale and its base weights set to WEIGHTS
    (CODING_STANDARDS "Run the real entry point"). The label set is three synthetic photos: one epoch trains with
    every batch adding points, the card names the base weights, the pipeline and albumentations' version, and
    nothing but the model, its card, its photos' results and its epochs' decoders (ML-47 D9) is left behind (ML-6 D12; the resume state is
    gone once they are written, ML-13 P2)."""

    WEIGHTS = FRAME = None

    def test_train_through_main_writes_only_the_model_its_card_and_its_epochs(self):
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            tmp = Path(tmp)
            raw = yaml.safe_load(PARAMS_FILE.read_text())
            raw["seg_ft"] = {**raw["seg_ft"], "weights": self.WEIGHTS, "epochs": 1, "batch_size": 2,
                             "point_share": 1.0}
            params = tmp / "params.yaml"
            params.write_text(yaml.safe_dump(raw, sort_keys=False))
            rows = toy_rows(tmp, [("train", 600, 900), ("val", 450, 300), ("neg_train", 500, 400)])
            before = {f for f in tmp.rglob("*")}
            read = RunConfig.from_params_yaml
            with (mock.patch.object(RunConfig, "from_params_yaml", lambda: read(params)),
                  mock.patch.object(ft, "MODEL_DIR", tmp / "m"), mock.patch.object(ft, "RESUME_ROOT", tmp / "resume"),
                  mock.patch.object(ft, "EPOCHS_ROOT", tmp / "epochs"),
                  mock.patch.object(ft, "label_rows", lambda session: rows)):
                ft.main(["train", "--labels", "toy", "--seed", "42", "--name", "toy_s42", "--threads", "4"])
            self.assertEqual({f.relative_to(tmp) for f in tmp.rglob("*")} - {f.relative_to(tmp) for f in before},
                             {Path("m"), Path("m/toy_s42.pt"), Path("m/toy_s42.json"), Path("m/toy_s42_photos.json"),
                              Path("epochs"), Path("epochs/toy_s42"), Path("epochs/toy_s42/epoch_01.pt")})
            card = json.loads((tmp / "m" / "toy_s42.json").read_text())
            self.assertEqual((card["name"], card["labels"], card["base_weights"], card["seg_ft"]["epochs"],
                              len(card["history"]), card["frame"]), ("toy_s42", "toy", self.WEIGHTS, 1, 2, self.FRAME))
            self.assertEqual(card["label_set"]["roles"], {"train": 1, "val": 1, "neg_train": 1, "neg_select": 0})
            # The transforms that ran: ADR 0027's shared groups expanded, no {use: <group>} left.
            self.assertEqual((card["albumentations"], card["seg_ft"]["augment"]),
                             ("2.0.8", read(params).seg_ft["augment"]))
            self.assertFalse([t for t in card["seg_ft"]["augment"] if "use" in t])
            self.assertEqual(card["history"][1]["point_steps"], 1)
            self.assertEqual(card["resumed_at"], [])
            self.assertEqual(card["frame_precision"], "float16")       # ML-40 D8


@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class EntryPointL0(EntryPointAtToyScale, unittest.TestCase):
    WEIGHTS, FRAME = L0_WEIGHTS, 512


@real_data
@unittest.skipUnless(HAVE_XL0, SKIP_XL0)
class EntryPointXL0(EntryPointAtToyScale, unittest.TestCase):
    WEIGHTS, FRAME = XL0_WEIGHTS, 1024


class Interrupted(Exception):
    """A host reboot, as the test sees it."""


class ToyRuns:
    """The fine-tune's command, main(), on a toy label set of five synthetic L0 photos, in a temporary
    directory per test: the run's model, card and resume slot, and its printed log."""


    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=REPO_ROOT)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.rows = toy_rows(Path(cls.tmp.name), [("train", 300, 400), ("train", 260, 340), ("val", 240, 320),
                                                 ("neg_train", 250, 300), ("neg_select", 220, 300)])

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=self.tmp.name))
        self.root = self.dir / "resume"
        self.epochs = self.dir / "epochs"

    def run_main(self, name: str, *, epochs: int = 3, seed: int = 42, rows=None, seg_ft=None, augment=None,
                 interrupt_at: int | None = None, extra: tuple[str, ...] = ()) -> str:
        """main() on the toy label set with seg_ft at toy scale (`seg_ft` and `augment` edit params.yaml's); the
        printed log. `interrupt_at`: the selection pass (0 before training, n after epoch n) that never returns,
        as if the host rebooted while epoch n ran."""
        raw = yaml.safe_load(PARAMS_FILE.read_text())
        raw["seg_ft"] = {**raw["seg_ft"], "weights": L0_WEIGHTS, "epochs": epochs, "batch_size": 2,
                         "point_share": 0.5, **(seg_ft or {})}
        raw["augment"] = {**raw["augment"], **(augment or {})}
        params = self.dir / f"params_{name}.yaml"
        params.write_text(yaml.safe_dump(raw, sort_keys=False))
        read, evaluate, calls = RunConfig.from_params_yaml, ft.evaluate, []

        def interrupting(*a, **k):
            calls.append(1)
            if len(calls) - 1 == interrupt_at:
                raise Interrupted
            return evaluate(*a, **k)

        out = io.StringIO()
        with (mock.patch.object(RunConfig, "from_params_yaml", lambda: read(params)),
              mock.patch.object(ft, "MODEL_DIR", self.dir / "m"), mock.patch.object(ft, "RESUME_ROOT", self.root),
              mock.patch.object(ft, "EPOCHS_ROOT", self.epochs),
              mock.patch.object(ft, "label_rows", lambda session: rows or self.rows),
              mock.patch.object(ft, "evaluate", interrupting), contextlib.redirect_stdout(out)):
            try:
                ft.main(["train", "--labels", "toy", "--seed", str(seed), "--name", name, "--threads", "2", *extra])
            except Interrupted:
                pass
        return out.getvalue()

    def photos(self, name: str) -> dict:
        return json.loads((self.dir / "m" / f"{name}_photos.json").read_text())

    def card(self, name: str) -> dict:
        return json.loads((self.dir / "m" / f"{name}.json").read_text())

    @staticmethod
    def without_seconds(history: list[dict]) -> list[dict]:
        return [{k: v for k, v in row.items() if k != "seconds"} for row in history]

@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class Resume(ToyRuns, unittest.TestCase):
    """Ticket ML-13 D7, D8 (plan P2): the stage's command keeps its best checkpoint and resume state on disk after
    every epoch, in outputs/seg_finetune/<name>/, and run again after a reboot it continues where it stopped: the
    model, history and chosen epoch are those of a run straight through. A state with other inputs is deleted and
    the run starts fresh; a run deletes other runs' leftovers, a toy run (`_toy`) only its own; nothing stays once
    the model is written. L0, five synthetic photos."""

    def test_a_run_stopped_in_epoch_2_and_run_again_gives_the_uninterrupted_model(self):
        # One name for both, in two directories: torch.save names its archive after the file.
        self.run_main("run")
        a, a_photos = self.card("run"), self.photos("run")
        self.setUp()
        self.run_main("run", interrupt_at=2)
        self.assertTrue((self.root / "run" / "resume.pt").exists())
        self.assertFalse((self.dir / "m" / "run.pt").exists())
        log = self.run_main("run")
        self.assertIn("resuming at epoch 2", log)
        b = self.card("run")
        self.assertEqual(len(a["history"]), 4)
        self.assertEqual((b["sha256"], self.without_seconds(b["history"]), b["chosen"]),
                         (a["sha256"], self.without_seconds(a["history"]), a["chosen"]))
        self.assertEqual(self.photos("run"), a_photos)
        self.assertEqual((a["resumed_at"], b["resumed_at"]), ([], [2]))
        self.assertFalse(self.root.exists())

    def test_a_state_with_other_inputs_is_deleted_and_the_run_starts_fresh(self):
        colour = yaml.safe_load(PARAMS_FILE.read_text())["augment"]["colour"]
        changed_colour = [{**colour[0], "args": {**colour[0]["args"], "brightness": 0.3}}, *colour[1:]]
        for change, differs in (({"seed": 7}, "seed"), ({"rows": self.rows[:-1]}, "label_set_sha256"),
                                ({"seg_ft": {"focal_weight": 10.0}}, "seg_ft"),
                                ({"augment": {"colour": changed_colour}}, "augment")):
            with self.subTest(differs):
                self.setUp()
                self.run_main("run", epochs=2, interrupt_at=2)
                self.assertTrue((self.root / "run" / "resume.pt").exists())
                log = self.run_main("run", epochs=2, **change)
                self.assertRegex(log, rf"is another run's \([^)]*\b{differs}\b[^)]*differ\): deleted, starting fresh")
                self.assertNotIn("resuming", log)
                self.assertEqual((self.card("run")["resumed_at"], len(self.card("run")["history"])), ([], 3))
                self.assertFalse(self.root.exists())

    def test_a_run_deletes_other_runs_leftovers_and_a_toy_run_only_its_own(self):
        leftover = self.root / "xl0_v6" / "resume.pt"
        leftover.parent.mkdir(parents=True)
        leftover.write_bytes(b"an interrupted real run's hours")
        self.run_main("xl0_v6_toy", epochs=1)
        self.assertTrue(leftover.exists())
        log = self.run_main("other", epochs=1)
        self.assertIn("deleting another run's resume state", log)
        self.assertFalse(self.root.exists())


@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class SelectionRule(ToyRuns, unittest.TestCase):
    """Ticket ML-47 D16-D19: a run writes every validation photo's result at every epoch, which give the card's scores
    again; the threshold and beta choose the epoch and touch no training; every epoch is trained."""

    def test_the_photos_file_gives_the_cards_scores_and_the_rule_changes_no_decoder(self):
        self.run_main("run")
        card, photos = self.card("run"), self.photos("run")
        self.assertEqual({k: len(v) for k, v in photos["ids"].items()}, {"val": 1, "neg_select": 1})
        self.assertEqual([e["epoch"] for e in photos["epochs"]], [0, 1, 2, 3])
        p = card["seg_ft"]
        self.assertEqual([ft.selection_score(e, p["select_min_area_frac"], p["select_beta"]) for e in photos["epochs"]],
                         [{k: h[k] for k in ("val_miou", "val_no_mask", "neg_select_empty", "score")} for h in card["history"]])
        epochs = {f.name: torch.load(f, weights_only=True)["mask_decoder"] for f in (self.epochs / "run").iterdir()}
        self.setUp()
        self.run_main("run", seg_ft={"select_min_area_frac": 0.0, "select_beta": 0.5})
        self.assertEqual(self.photos("run"), photos)
        for name, decoder in epochs.items():
            again = torch.load(self.epochs / "run" / name, weights_only=True)["mask_decoder"]
            self.assertTrue(all(torch.equal(v, again[k]) for k, v in decoder.items()), name)

    def test_no_run_stops_early(self):
        flat = {"val_miou": 0.5, "val_no_mask": 0, "neg_select_empty": 1.0, "score": 0.5}
        with mock.patch.object(ft, "selection_score", lambda *a: dict(flat)):
            self.run_main("run", epochs=12)
        self.assertEqual((len(self.card("run")["history"]), self.card("run")["chosen"]["epoch"]), (13, 0))


@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class EveryEpochKept(ToyRuns, unittest.TestCase):
    """Ticket ML-47 D9: a run leaves each epoch's decoder in outputs/seg_epochs/<name>/, and saving them changes
    nothing else about it."""

    def decoders(self, name: str) -> dict[str, dict]:
        return {f.name: torch.load(f, weights_only=True) for f in sorted((self.epochs / name).iterdir())}

    def assert_same(self, a: dict, b: dict) -> None:
        self.assertEqual({k: v for k, v in a.items() if k != "mask_decoder"},
                         {k: v for k, v in b.items() if k != "mask_decoder"})
        self.assertEqual(list(a["mask_decoder"]), list(b["mask_decoder"]))
        for k, v in a["mask_decoder"].items():
            self.assertTrue(torch.equal(v, b["mask_decoder"][k]), k)

    def test_saving_them_changes_no_byte_of_the_model_and_the_chosen_one_is_the_model(self):
        with mock.patch.object(ft, "save_epoch"):
            self.run_main("run")
        without = self.card("run")
        self.assertFalse(self.epochs.exists())
        self.setUp()
        self.run_main("run")
        card, saved = self.card("run"), self.decoders("run")
        self.assertEqual((card["sha256"], self.without_seconds(card["history"]), card["chosen"]),
                         (without["sha256"], self.without_seconds(without["history"]), without["chosen"]))
        self.assertEqual(list(saved), ["epoch_01.pt", "epoch_02.pt", "epoch_03.pt"])
        self.assertGreater(card["chosen"]["epoch"], 0)
        self.assert_same(saved[f"epoch_{card['chosen']['epoch']:02d}.pt"],
                         torch.load(self.dir / "m" / "run.pt", weights_only=True))

    def test_a_resumed_run_has_every_epoch_of_an_uninterrupted_one(self):
        self.run_main("run")
        whole = self.decoders("run")
        self.setUp()
        self.run_main("run", interrupt_at=2)
        self.assertEqual(list(self.decoders("run")), ["epoch_01.pt"])
        self.assertIn("resuming at epoch 2", self.run_main("run"))
        resumed = self.decoders("run")
        self.assertEqual(list(resumed), list(whole))
        for name in whole:
            self.assert_same(resumed[name], whole[name])

    def test_a_fresh_start_empties_its_own_folder_and_no_other(self):
        self.run_main("first", epochs=2)
        self.run_main("second", epochs=2)
        self.assertEqual(list(self.decoders("first")), ["epoch_01.pt", "epoch_02.pt"])
        self.run_main("second", epochs=1, seed=7)
        self.assertEqual(list(self.decoders("second")), ["epoch_01.pt"])
        self.assertEqual(list(self.decoders("first")), ["epoch_01.pt", "epoch_02.pt"])


@real_data
@unittest.skipUnless(HAVE_L0, SKIP_L0)
class WarmStart(ToyRuns, unittest.TestCase):
    """Ticket ML-16 D7: `--init models/seg/<model>.pt` starts the run from that fine-tuned decoder. Epoch 0's
    selection is the init's chosen epoch's, so the run only keeps a decoder that beats it; the card and the
    fingerprint name the init by its sha256; a decoder of other base weights is refused before any training."""

    def test_the_run_starts_at_the_inits_score_and_records_it(self):
        self.run_main("first", epochs=2)
        first, init = self.card("first"), self.dir / "m" / "first.pt"
        # A trained decoder, so that starting from it differs from starting from the pretrained one.
        self.assertGreater(first["chosen"]["epoch"], 0)
        self.assertNotEqual(first["chosen"]["score"], first["history"][0]["score"])
        log = self.run_main("second", epochs=1, seed=7, extra=("--init", str(init)))
        second = self.card("second")
        metrics = ("val_miou", "neg_select_empty", "score")
        self.assertEqual({k: second["history"][0][k] for k in metrics}, {k: first["chosen"][k] for k in metrics})
        self.assertEqual((first["init"], second["init"]["sha256"]), (None, sha256_file(init)))
        self.assertEqual(second["base_weights"], first["base_weights"])
        self.assertNotIn("starting fresh", log)

    def test_an_init_changes_the_fingerprint(self):
        self.run_main("first", epochs=1)
        init = self.dir / "m" / "first.pt"
        self.run_main("run", epochs=2, interrupt_at=2)
        log = self.run_main("run", epochs=2, extra=("--init", str(init)))
        self.assertRegex(log, r"is another run's \([^)]*\binit_sha256\b[^)]*differ\): deleted, starting fresh")

    def test_a_decoder_of_other_base_weights_is_refused(self):
        self.run_main("first", epochs=1)
        ck = torch.load(self.dir / "m" / "first.pt", weights_only=True)
        other = self.dir / "other.pt"
        torch.save({**ck, "base_weights_sha256": "0" * 64}, other)
        with self.assertRaisesRegex(ValueError, "base_weights_sha256"):
            self.run_main("second", epochs=1, extra=("--init", str(other)))
        self.assertFalse((self.dir / "m" / "second.pt").exists())


class ResumeFingerprintCode(unittest.TestCase):
    """The resume fingerprint hashes the code every fine-tune stage in dvc.yaml depends on (plan P2), so a code
    change DVC would rerun the stage for also stops a resume."""

    def test_the_code_deps_are_the_stages(self):
        stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
        for name, stage in stages.items():
            do = stage.get("do", stage)
            if not do["cmd"].startswith("python -m coffeecv.seg_finetune ") or do.get("frozen"):
                continue
            with self.subTest(name):
                code = [d for d in do["deps"] if not d.startswith(("data/", "models_pretrained/", "models/"))]
                self.assertEqual(sorted(code), sorted(ft.CODE_DEPS))


if __name__ == "__main__":
    unittest.main()
