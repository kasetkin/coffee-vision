"""Ticket ML-2 P5: decoder-only fine-tuning of the segmenter (D7 (a), plan §8); ticket ML-5 P8: on the owner's
labels of a labelling session, with point prompts (D15); ticket ML-6 P5: augmented as it trains (D12). One DVC
stage:

    python -m coffeecv.seg_finetune train --labels pass3 --seed 123 --name xl0_v3 --threads 8
                                                        # XL0-v3's stage (ML-6 P6)

Labels come from data/ml5_labels/<session>/labels.csv (seg_review.py, the owner's verdicts): every accepted
positive and every negative (an empty label, D14) of the training and validation splits. Dropped photos are left
out, a pending one stops the run, and a test photo stops it too (D4): a row whose split is test, or whose photo
labels/ml5/seg_dataset.yaml puts in test by its sha256 (ticket ML-40 R2, D11). Roles, by split (D8):

    train       training positives
    val         validation positives: checkpoint selection only
    neg_train   training negatives
    neg_select  validation negatives: checkpoint selection only

ML-2's fine-tunes (ft_s{42,123,7}, code at a1e73e3) and ML-5's XL0-v1 and v2 (an embedding cache of 4 dihedral
views, code at 46ec14c) left dvc.yaml on 2026-10-21; they are in git history.

Data (ML-6 D12, docs/adr/0018): nothing is cached, and nothing augmented is written. At the start of a run each
training photo (train, neg_train) is checked against labels.csv's sha256, resized to the encoder's frame by
serving's resize, model_io.sam_resize (the long side to 512 for L0, 1024 for XL0; float32 in [0, 1], no rounding),
and held in memory as float16 (TrainSet; ML-40 D8, analysis/ml40/p4_precision.txt) with its label at the same size
(INTER_AREA, >= 0.5). The augmentation takes the frame as float32 in [0, 1]; HueSaturationValue and
ImageCompression return 8-bit steps on it, the others float. Each sample is augmented when it is drawn, by seg_ft.augment
(albumentations transforms built by name, strictly by coffeecv.augment since ML-8 P2, seeded from the run's seed; a spatial transform moves the label with
the photo, and a warp fills the label's exposed border with IGNORE), its label padded with IGNORE as SamPad pads
the image, and encoded by the frozen encoder after the scaling and padding serving's model_io.sam_input applies
(frame_input). The validation photos are not augmented: they are encoded once per
run at full resolution, as at serving, and held in memory, so checkpoint selection is deterministic.

Training (seg_ft in params.yaml): the image encoder and prompt encoder are frozen, the mask decoder trains. The
prompt is the serving prompt, one whole-image box, and the loss is on the output serving keeps (seg_mask_select,
multi3), upsampled to the encoder's frame. A point_share of the batches add 1 to max_points points to the box
(ML-5 D15, SAM's recipe): drawn uniformly from the error region of that sample's box-only prediction, an include
point where the label is bean and an exclude point where it is not, and decoded through the same output (D23),
as a redraw on the review page decodes them. Checkpoint selection stays box-only. The loss is focal_weight x focal
+ dice_weight x soft dice (smooth 1) + iou_weight x MSE of the IoU head against the IoU it achieves. Each epoch
shows every train positive once, augmented; each batch holds neg_share negatives, drawn with replacement. AdamW
with cosine decay to lr_min. Every run trains all its epochs (ML-47 D19: no early stopping, so that another rule can
choose the epoch afterwards); the epoch with the best selection score is kept.

The selection score (ML-47 D17, D18; `selection_score`) is an F-beta over the validation photos, beta seg_ft.select_beta.
A mask over at most seg_ft.select_min_area_frac of the photo is no mask (the fine-tune's own threshold; params.yaml
seg_min_area_frac is serving's, ML-5 P11). TP is the sum of the positives' IoU, 0 for one with no mask; FN is the
positives less TP; FP is the negatives with a mask. Until ML-47 D17 it was (mean val IoU + share of negatives under
8.3%) / 2: scores of cards from before and after do not compare.

Resume (ticket ML-13 D7, D8; plan P2): after every epoch the run writes, atomically, outputs/seg_finetune/<name>/
resume.pt: the epoch, the decoder, the optimizer, the schedule, the torch, numpy and augmentation random states, the
best epoch's decoder and metrics, the history, the photos' results, and a fingerprint of what the run reads (run_fingerprint). Run again
with the same arguments (dvc repro -s after a reboot), it rebuilds the photos and validation encodings and
continues at the next epoch, training as an uninterrupted run would. A state with another fingerprint is deleted
and the run starts fresh; a run deletes every other name's slot when it starts, except a toy run (a name ending
_toy), which touches its own only; the slot goes once the model and its card are written. It is not a DVC output:
DVC deletes those before it reruns a stage. A reboot after the model is written and before DVC writes dvc.lock
leaves the model and no slot: then `dvc commit` the stage (after checking the card's chosen), do not rerun it.

Every epoch kept (ticket ML-47 D9): each epoch's decoder is also written, atomically, to
outputs/seg_epochs/<name>/epoch_NN.pt, in the finished model's format, so that another epoch can be looked at without
training again. Apart from the slots, which a run deletes for every other name; no run deletes another's epochs. A run
that starts fresh empties its own folder first, one that resumes keeps it. Not a DVC output, and nothing reads it here.

Warm start (ticket ML-16 D7): `--init models/seg/<model>.pt` loads a fine-tuned decoder of the same base weights,
output and prompt before the run, so it refines that decoder rather than the pretrained one (the optimizer starts
fresh). Epoch 0's selection is then the init's own, so a run that never beats it writes the init's decoder again. The
init's sha256 is in the fingerprint and the card; the card's base_weights stay the pretrained base it loads over.

The card (ticket ML-46 D2, D10; coffeecv.card): `--device cuda` runs the frozen encoder on bighome's GTX 770, for the
training samples and the validation photos alike; the rest, random draws and all, stays here. A sample goes to the card
as soon as it is augmented, so the card works ahead of the decoder within a batch and never across one: the next
batch's draw comes after this one's point prompts, from the same stream, on either device. The device is in the
fingerprint and the card; before each epoch is saved the reference check runs, and stops the run if it fails.

Out: models/seg/<name>.pt ({"mask_decoder", "base_weights_sha256", ...}) + .json (params with the pipeline,
albumentations' version, the training frames' precision, label session and label-set hash, history, the chosen
epoch, the epochs a run resumed at) + _photos.json (ML-47 D16: at every epoch, each validation photo's mask share and
each positive's IoU, all that `selection_score` reads, so another threshold or beta needs no decoder;
analysis/ml47/rescore_epochs.py).
segment_beans.SegParams(weights=..., decoder=...) loads it over the pretrained weights it was fine-tuned from,
which the card's base_weights names (segment_beans.decoder_base).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from coffeecv import augment, card, model_io
from coffeecv.canonical_store import load_for_record
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.repo_files import atomic_write, differing_keys, read_csv, remove_tree, sha256_file, tree_sha256
from coffeecv.sam_loader import build_sam, variant_of
from coffeecv.seg_dataset import load_seg_dataset

LABELS_ROOT = REPO_ROOT / "data" / "ml5_labels"     # seg_review.MASK_ROOT: <session>/labels.csv
MODEL_DIR = REPO_ROOT / "models" / "seg"
RESUME_ROOT = REPO_ROOT / "outputs" / "seg_finetune"   # <name>/resume.pt, a run's slot (ML-13 P2); not a DVC output
EPOCHS_ROOT = REPO_ROOT / "outputs" / "seg_epochs"      # <name>/epoch_NN.pt, every epoch's decoder (ML-47 D9)
TOY_SUFFIX = "_toy"               # a toy run touches its own slot only
# The fine-tune stages' code deps in dvc.yaml (a test holds them); the canonical modules since ML-19 P6 (photos are
# read from the canonical store), first a dep of seg_ml16_finetune; model_io since ML-40 P4 (TrainSet's frames are
# its sam_resize), first a dep of seg_ml40_refine.
# the code and files a run reads besides its data and weights; seg_dataset.* since ML-40 P2, label_rows' test-split check
CODE_DEPS = ("coffeecv/seg_finetune.py", "coffeecv/augment.py", "coffeecv/sam_loader.py", "coffeecv/canonical.py",
             "coffeecv/canonical_store.py", "coffeecv/model_io.py", "coffeecv/seg_dataset.py",
             "labels/ml5/seg_dataset.yaml", "third_party/efficientvit/efficientvit", *card.CODE)
LOW = 256                         # the decoder's low-res logits
PROMPT_FRAME = 1024               # SAM's prompt coordinates (model.image_size[0])
IGNORE = 255
ROLES = {("accepted", "train"): "train", ("accepted", "validation"): "val",
         ("negative", "train"): "neg_train", ("negative", "validation"): "neg_select"}
TRAIN_ROLES, SELECT_ROLES = ("train", "neg_train"), ("val", "neg_select")


@dataclass(frozen=True)
class FtParams:
    weights: str                  # the pretrained base under models_pretrained/ (params.yaml); its variant sets the frame
    augment: tuple[dict, ...] = ()        # ML-6 D12, D16: albumentations transforms, each {transform, p, args}
    epochs: int = 40
    batch_size: int = 8
    lr: float = 1e-4
    lr_min: float = 1e-6
    weight_decay: float = 1e-4
    focal_weight: float = 20.0
    dice_weight: float = 1.0
    iou_weight: float = 1.0
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    neg_share: float = 0.5
    point_share: float = 0.0      # share of batches that add points to the box (D15)
    max_points: int = 3
    select_min_area_frac: float = 0.01    # selection: a mask over at most this share is no mask; 0 = any pixel is one
    select_beta: float = 2.0              # selection's F-beta: over 1, a lost positive costs more than a masked negative

    @classmethod
    def from_config(cls, cfg: RunConfig) -> "FtParams":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg.seg_ft) - known)
        if unknown:
            raise ValueError(f"params.yaml seg_ft sets keys seg_finetune does not define: {', '.join(unknown)}")
        if "weights" not in cfg.seg_ft:
            raise ValueError("params.yaml seg_ft.weights must name the pretrained base (no default: it is the one "
                             "place the fine-tune's base is written)")
        p = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.seg_ft.items()})
        if not 0 <= p.point_share <= 1 or p.max_points < 1:
            raise ValueError("seg_ft.point_share must be in [0, 1] and max_points at least 1")
        if not 0 <= p.select_min_area_frac < 1 or not p.select_beta > 0:
            raise ValueError("seg_ft.select_min_area_frac must be in [0, 1) and select_beta positive")
        variant_of(p.weights)
        build_augment(p.augment, seed=0)
        return p


# ---------------------------------------------------------------- augmentation (ML-6 D12, D16)

def _fill_mask_is_ignore(cls, args: dict) -> str | None:
    """The fine-tune's own rule on top of coffeecv.augment's: a transform that fills a mask (a warp's exposed
    border) fills it with IGNORE."""
    if "fill_mask" in inspect.signature(cls).parameters and args.get("fill_mask") != IGNORE:
        return f"must set fill_mask: {IGNORE} (the label's ignore value)"
    return None


def compose_augment(spec, seed: int):
    """seg_ft.augment as an albumentations Compose, built strictly by coffeecv.augment (ML-8 P2)."""
    return augment.build(spec, where="seg_ft.augment", seed=seed, check=_fill_mask_is_ignore)


class Augmenter:
    """(photo HxWx3 float32 in [0, 1], label HxW uint8) -> the same, augmented by seg_ft.augment in a stream seeded
    by the run's seed: a spatial transform moves the label with the photo, a pixel transform leaves it as it is.

    The stream's state, for a resume (ML-13 P2): albumentations 2.0.8 seeds the Compose and each transform in it,
    nested ones included, with a numpy and a Python generator of its own; `rng_state` holds every pair, in the
    order the tree is walked, and `set_rng_state` restores them in place."""

    def __init__(self, spec, seed: int):
        self.pipe = compose_augment(spec, seed) if spec else None

    def __call__(self, rgb: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.pipe is None:
            return rgb, label
        out = self.pipe(image=rgb, mask=label)
        return out["image"], out["mask"]

    def _nodes(self) -> list:
        A = augment.albumentations()

        def walk(t):
            yield t
            if isinstance(t, A.BaseCompose):
                for c in t.transforms:
                    yield from walk(c)
        return list(walk(self.pipe)) if self.pipe is not None else []

    def rng_state(self) -> list:
        return [(t.random_generator.bit_generator.state, t.py_random.getstate()) for t in self._nodes()]

    def set_rng_state(self, state: list) -> None:
        nodes = self._nodes()
        if len(state) != len(nodes):
            raise ValueError(f"augment state of {len(state)} transforms for a pipeline of {len(nodes)}")
        for t, (np_state, py_state) in zip(nodes, state):
            t.random_generator.bit_generator.state = np_state
            t.py_random.setstate(py_state)


def build_augment(spec, seed: int) -> Augmenter:
    """`spec` (seg_ft.augment) as an Augmenter seeded by `seed`."""
    return Augmenter(spec, seed)


# ---------------------------------------------------------------- geometry

def frame_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """SAM's ResizeLongestSide.get_preprocess_shape."""
    s = long_side / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


def encoder_frame(model) -> int:
    """The side of the padded square the encoder sees, and the frame labels and the loss live in: 512 for L*,
    1024 for XL* (SamResize/SamPad at model.image_size[1])."""
    return int(model.image_size[1])


def label_at(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A full-resolution bool mask -> uint8 at `size` (h, w): 1 bean, 0 not."""
    return (cv2.resize(mask.astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)


def pad_label(label: np.ndarray, frame: int) -> np.ndarray:
    """A label at the photo's resized size -> frame x frame, IGNORE on the padding (bottom/right, as SamPad pads
    the image)."""
    out = np.full((frame, frame), IGNORE, np.uint8)
    out[:label.shape[0], :label.shape[1]] = label
    return out


def label_in_frame(mask: np.ndarray, frame: int) -> np.ndarray:
    """A full-resolution bool mask -> uint8 frame x frame: 1 bean, 0 not, IGNORE on the padding."""
    return pad_label(label_at(mask, frame_size(*mask.shape, frame)), frame)


def whole_box(h: int, w: int) -> np.ndarray:
    """The serving prompt, one whole-image box [x0, y0, x1, y1], in the prompt frame (BeanSegmenter._decode)."""
    fh, fw = frame_size(h, w, PROMPT_FRAME)
    return np.array([0.0, 0.0, (w - 1) * fw / w, (h - 1) * fh / h], np.float32)


# ---------------------------------------------------------------- the label set, held in memory

def label_rows(session: str, dataset: list[dict] | None = None) -> list[dict]:
    """A labelling session's labels.csv rows that train or select, each with its role (ROLES). Dropped photos are
    left out; a pending photo or a test photo is an error: a row whose split column is not training or validation,
    and (ML-40 R2, D11) a row whose photo `dataset` (default labels/ml5/seg_dataset.yaml) puts in test by its sha256,
    whatever the row says. A photo the dataset no longer lists reads as before."""
    rows = read_csv(LABELS_ROOT / session / "labels.csv")
    if bad := [r["path"] for r in rows if r["split"] not in ("train", "validation")]:
        raise ValueError(f"session {session}: {len(bad)} photos outside training and validation, e.g. {bad[0]}")
    split_of = {e["sha256"]: e["split"] for e in (load_seg_dataset() if dataset is None else dataset)}
    if test := [r["path"] for r in rows if split_of.get(r["photo_sha256"]) == "test"]:
        raise ValueError(f"session {session}: {len(test)} photos the segmenter dataset puts in test: "
                         + ", ".join(test[:5]))
    if pending := [r["path"] for r in rows if r["status"] == "pending"]:
        raise ValueError(f"session {session}: {len(pending)} photos still pending, e.g. {pending[0]}")
    return [{**r, "role": ROLES[r["status"], r["split"]]} for r in rows if r["status"] != "dropped"]


def label_set_sha256(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(f"{r['id']} {r['photo_sha256']} {r['mask_sha256']} {r['role']}\n".encode())
    return h.hexdigest()


def label_set(session: str, rows: list[dict]) -> dict:
    """What the card records of the labels: the session, the label-set hash and the photos per role."""
    return {"session": session, "label_set_sha256": label_set_sha256(rows), "n": len(rows),
            "roles": {k: sum(r["role"] == k for r in rows) for k in (*TRAIN_ROLES, *SELECT_ROLES)}}


def load_pair(r: dict) -> tuple[np.ndarray, np.ndarray]:
    """(photo, bool label) of a labels.csv row at full resolution: the original checked against its sha256, the
    photo read from its canonical photo (ticket ML-19 P6; pass14's labels are in that geometry)."""
    rgb = load_for_record(r["path"], r["photo_sha256"])
    mask = np.array(Image.open(REPO_ROOT / r["mask"])) > 0
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"{r['id']}: label {mask.shape} does not match photo {rgb.shape[:2]}")
    return rgb, mask


FRAME_DTYPE = np.float16          # TrainSet's frames in memory (ML-40 D8, analysis/ml40/p4_precision.txt)


class TrainSet:
    """The training photos (train, neg_train) and their labels, loaded once and held in memory at the encoder's
    frame; `pos` and `neg` index them. `sample` augments one as it is drawn.

    Each frame is serving's resize, model_io.sam_resize (float32 in [0, 1], no rounding), held as float16 and
    handed out as float32 (ML-40 D8): float16 rounds by at most 2^-12, 0.062 of a level, where the augmentation's
    value transforms change a sample by a median 14.3 levels (analysis/ml40/p4_precision.txt). pass18's 1,210
    training photos take about 5.8 GB so, against 11.5 GB in float32."""

    def __init__(self, rows: list[dict], frame: int):
        self.frame = frame
        self.items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.pos, self.neg = [], []
        for r in rows:
            if r["role"] not in TRAIN_ROLES:
                continue
            rgb, mask = load_pair(r)
            small = model_io.sam_resize(rgb, frame).astype(FRAME_DTYPE)
            (self.pos if r["role"] == "train" else self.neg).append(len(self.items))
            self.items.append((small, label_at(mask, small.shape[:2]), whole_box(*rgb.shape[:2])))

    def sample(self, i: int, aug) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """(photo at the frame, float32 in [0, 1], augmented by `aug` unless None; its label padded to frame x frame;
        the whole-image box 1 x 4 in the prompt frame, the photo's own, which a spatial transform keeps)."""
        rgb, label, box = self.items[i]
        rgb = rgb.astype(np.float32)
        if aug is not None:
            shape = rgb.shape
            rgb, label = aug(rgb, label)
            if rgb.shape != shape or label.shape != shape[:2]:
                raise ValueError(f"seg_ft.augment changed a photo's shape {shape} -> {rgb.shape}: the box and the "
                                 "padding would no longer fit it")
        return rgb, pad_label(label, self.frame), torch.from_numpy(box)[None]


def frame_input(frame01: np.ndarray, side: int) -> np.ndarray:
    """A training frame (TrainSet.sample's photo: float32 in [0, 1], its long side at `side`) to the encoder's input,
    float32 [1, 3, side, side]: scaled by SAM's mean and std and padded with zeros at the bottom and right, the
    steps model_io.sam_input takes after its resize."""
    ih, iw = frame01.shape[:2]
    x = np.zeros((1, 3, side, side), dtype=np.float32)
    x[0, :, :ih, :iw] = model_io._to_chw_normalised(frame01, model_io.SAM_MEAN, model_io.SAM_STD)
    return x


class Encoder:
    """The frozen encoder (1 x 3 x side x side -> 1 x 256 x 64 x 64) on this process's CPU, or with `device` cuda on
    the card. `submit` hands an input over and returns what gives its embedding: the CPU encodes when asked for it, the
    card at once."""

    def __init__(self, model, weights: str, weights_sha256: str, device: str = "cpu",
                 command: list[str] | None = None):
        self.model, self.side = model, encoder_frame(model)
        self.card = None if device == "cpu" else card.Card(
            weights, weights_sha256, (1, 3, self.side, self.side), lambda x: self._on_cpu(x).numpy(), command)

    @torch.no_grad()
    def _on_cpu(self, x: np.ndarray) -> torch.Tensor:
        return self.model.image_encoder(torch.from_numpy(x))

    def submit(self, x: np.ndarray) -> Callable[[], torch.Tensor]:
        if self.card is None:
            return lambda: self._on_cpu(x)
        future = self.card.submit(x)
        return lambda: torch.from_numpy(future.result()[0])

    def photo(self, rgb: np.ndarray) -> torch.Tensor:
        """The embedding of a photo, as at serving (model_io.sam_input)."""
        return self.submit(model_io.sam_input(rgb, self.side)[0])()

    def frame(self, frame01: np.ndarray) -> Callable[[], torch.Tensor]:
        """What gives the embedding of a training frame (frame_input)."""
        return self.submit(frame_input(frame01, self.side))

    def check(self, when: str) -> None:
        if self.card is not None:
            self.card.check(when)

    def record(self) -> dict:
        return {"device": "cpu"} if self.card is None else self.card.record()

    def close(self) -> None:
        if self.card is not None:
            self.card.close()


class Selection:
    """The validation photos (val, neg_select), unaugmented, encoded once at full resolution as at serving and
    held in memory: `val` and `neg`, lists of (embedding, label frame x frame, box), and `ids`, the photos' by role."""

    def __init__(self, rows: list[dict], encoder: Encoder):
        frame = encoder.side
        self.val, self.neg = [], []
        self.ids = {role: [r["id"] for r in rows if r["role"] == role] for role in SELECT_ROLES}
        if not self.ids["val"]:
            raise ValueError("no validation positive: nothing to choose an epoch by")
        for r in rows:
            if r["role"] not in SELECT_ROLES:
                continue
            rgb, mask = load_pair(r)
            item = (encoder.photo(rgb), torch.from_numpy(label_in_frame(mask, frame)),
                    torch.from_numpy(whole_box(*rgb.shape[:2]))[None])
            (self.val if r["role"] == "val" else self.neg).append(item)


def batch_split(data: TrainSet, p: FtParams) -> tuple[int, int]:
    """(positives, negatives) per batch."""
    n_neg = round(p.batch_size * p.neg_share) if data.neg else 0
    return p.batch_size - n_neg, n_neg


def epoch_batches(data: TrainSet, p: FtParams, rng: np.random.Generator, aug,
                  prepare: Callable[[tuple], tuple] = lambda sample: sample) -> Iterator[tuple[list, bool]]:
    """One epoch, drawn and augmented as it goes: (samples, with_points) a step, each sample `TrainSet.sample`'s,
    through `prepare` as soon as it is augmented.
    Every training positive once in a random order; negatives drawn with replacement; a point_share of the
    batches add points."""
    n_pos, n_neg = batch_split(data, p)
    order = rng.permutation(data.pos)
    for s in range(math.ceil(len(data.pos) / n_pos)):
        batch = list(order[s * n_pos:(s + 1) * n_pos]) + (list(rng.choice(data.neg, n_neg)) if n_neg else [])
        with_points = bool(rng.random() < p.point_share)
        yield [prepare(data.sample(int(i), aug)) for i in batch], with_points


# ---------------------------------------------------------------- resume after a reboot (ML-13 D7, D8; plan P2)

def run_fingerprint(seed: int, name: str, cfg: RunConfig, p: FtParams, rows: list[dict], weights_sha256: str,
                    init: dict | None = None, device: str = "cpu") -> dict:
    """What a run reads, so a resume continues only the run it was saved by: what the fine-tune stage in dvc.yaml
    lists (code, labels, base weights, the --init decoder, params seg_ft (--lr applied, its shared groups expanded),
    augment, seg_prompt and seg_mask_select), with the seed, the name, the threads, the library versions and the device
    (card.fingerprint). One flat dict,
    so a mismatch names its keys."""
    return {"seed": seed, "name": name, "threads": torch.get_num_threads(), "torch": str(torch.__version__),
            "device": device, "albumentations": augment.version(), "label_set_sha256": label_set_sha256(rows),
            "base_weights_sha256": weights_sha256, "init_sha256": init and init["sha256"], "seg_ft": json.dumps(asdict(p), sort_keys=True),
            "augment": json.dumps(cfg.augment, sort_keys=True), "seg_prompt": cfg.seg_prompt,
            "seg_mask_select": cfg.seg_mask_select,
            **{f"sha256 {d}": tree_sha256(REPO_ROOT / d) for d in CODE_DEPS}}


def drop_slot(name: str) -> None:
    """Delete a run's slot, and RESUME_ROOT once empty."""
    remove_tree(RESUME_ROOT / name)


class ResumeSlot:
    """A run's resume state, RESUME_ROOT/<name>/resume.pt, written after every epoch (D7): the epoch, the
    decoder, the optimizer, the schedule, the torch, numpy and augmentation random states, the best epoch's
    decoder and metrics, the history, the photos' results, and the run's fingerprint. Outside DVC's outputs, which DVC deletes before it
    reruns a stage. Leftovers go (D8): `open` deletes every other name's slot, unless this run is a toy (`_toy`),
    so a toy run cannot delete an interrupted real run's hours; a state in this slot with another fingerprint is
    deleted and the run starts fresh."""

    def __init__(self, name: str, fingerprint: dict):
        self.name, self.fingerprint = name, fingerprint
        self.file = RESUME_ROOT / name / "resume.pt"

    def open(self) -> dict | None:
        """The state to resume from, or None to start fresh, after the leftovers are deleted."""
        if not self.name.endswith(TOY_SUFFIX) and RESUME_ROOT.is_dir():
            for other in sorted(RESUME_ROOT.iterdir()):
                if other.name != self.name:
                    print(f"deleting another run's resume state: {other}", flush=True)
                    drop_slot(other.name)
        if not self.file.exists():
            return None
        try:
            state = torch.load(self.file, map_location="cpu", weights_only=True)
            saved = state["fingerprint"]
        except Exception as e:                       # noqa: BLE001 -- unreadable is a leftover too
            print(f"resume state {self.file} unreadable ({e}): deleted, starting fresh", flush=True)
            drop_slot(self.name)
            return None
        if saved != self.fingerprint:
            differ = differing_keys(saved, self.fingerprint)
            print(f"resume state {self.file} is another run's ({', '.join(differ)} differ): deleted, starting fresh",
                  flush=True)
            drop_slot(self.name)
            return None
        return state

    def save(self, state: dict) -> None:
        atomic_write(self.file, lambda f: torch.save({**state, "fingerprint": self.fingerprint}, f))


def checkpoint(state: dict, weights_sha256: str, cfg: RunConfig) -> dict:
    """What a decoder's file holds: a finished model's (write_model) and each epoch's (save_epoch) alike."""
    return {"mask_decoder": state, "base_weights_sha256": weights_sha256, "output": cfg.seg_mask_select,
            "prompt": cfg.seg_prompt}


def save_epoch(name: str, epoch: int, state: dict, weights_sha256: str, cfg: RunConfig) -> None:
    """The epoch's decoder, EPOCHS_ROOT/<name>/epoch_NN.pt (ML-47 D9)."""
    atomic_write(EPOCHS_ROOT / name / f"epoch_{epoch:02d}.pt",
                 lambda f: torch.save(checkpoint(state, weights_sha256, cfg), f))


# ---------------------------------------------------------------- the decoder pass and the loss

def decode(model, emb: torch.Tensor, box: torch.Tensor, k: int,
           points: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Output k's logits in the encoder's padded frame (encoder_frame) and its predicted IoU (scalar), for one image.
    `points` (coordinates 1 x n x 2 in the prompt frame, labels 1 x n: 1 include, 0 exclude) join the box, as
    SamPredictor.predict_torch passes them (the review page's redraw, segment_beans.decode_points)."""
    sparse, dense = model.prompt_encoder(points=points, boxes=box, masks=None)
    low, iou = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                  multimask_output=k > 0)
    j = k - 1 if k > 0 else 0
    frame = encoder_frame(model)
    up = F.interpolate(low[:, j:j + 1], (frame, frame), mode="bilinear", align_corners=False)
    return up[0, 0], iou[0, j]


def frame_to_prompt(xy: np.ndarray, frame: int) -> np.ndarray:
    """Pixel (x, y) in the encoder's frame -> SAM's prompt frame (pixel centres; both frames scale the photo's
    long side, to `frame` and to PROMPT_FRAME)."""
    return (np.asarray(xy, np.float32) + 0.5) * (PROMPT_FRAME / frame)


def error_points(logits: torch.Tensor, label: torch.Tensor, n: int, rng: np.random.Generator):
    """`n` points drawn uniformly from where the prediction (logits > 0) disagrees with the label on the valid
    pixels: include (1) where the label is bean, exclude (0) where it is not. None when there is no error.
    Returns (coordinates 1 x n x 2 in the prompt frame, labels 1 x n)."""
    valid = label != IGNORE
    target = label == 1
    ys, xs = torch.nonzero(valid & ((logits > 0) != target), as_tuple=True)
    if len(ys) == 0:
        return None
    pick = rng.integers(len(ys), size=n)
    xy = np.stack([xs[pick].numpy(), ys[pick].numpy()], axis=1)
    lab = target[ys[pick], xs[pick]].to(torch.int)
    return torch.from_numpy(frame_to_prompt(xy, label.shape[-1]))[None], lab[None]


def output_index(mask_select: str) -> int:
    """0 = the single-mask token, 1-3 = multi1..multi3. best_iou has no fixed output to train."""
    if mask_select == "single":
        return 0
    if mask_select.startswith("multi"):
        return int(mask_select[-1])
    raise ValueError(f"seg_mask_select {mask_select!r}: fine-tuning needs a fixed output")


def losses(logits: torch.Tensor, iou_pred: torch.Tensor, label: torch.Tensor, p: FtParams) -> dict:
    """Focal + soft dice on the valid (non-padding) pixels, MSE of the IoU head against the achieved IoU."""
    valid = label != IGNORE
    x = logits[valid]
    t = (label[valid] == 1).float()
    prob = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, t, reduction="none")
    pt = prob * t + (1 - prob) * (1 - t)
    alpha = p.focal_alpha * t + (1 - p.focal_alpha) * (1 - t)
    focal = (alpha * (1 - pt) ** p.focal_gamma * ce).mean()
    dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
    with torch.no_grad():
        iou_true = hard_iou(x > 0, t > 0)
    mse = (iou_pred - iou_true) ** 2
    total = p.focal_weight * focal + p.dice_weight * dice + p.iou_weight * mse
    return {"total": total, "focal": focal.detach(), "dice": dice.detach(), "iou_mse": mse.detach()}


def hard_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """IoU of two bool masks; 1 when both are empty (a correct empty mask on a negative)."""
    union = (pred | target).sum()
    return (pred & target).sum() / union if union > 0 else torch.tensor(1.0)


@torch.no_grad()
def evaluate(model, sel: Selection, k: int) -> dict[str, list[float]]:
    """Each validation photo's result, unaugmented: the share of the photo its mask covers, and on a positive its IoU
    with the label. To 6 decimals, finer than one pixel of the 1024 px frame, so an empty mask alone gives 0; the
    score is computed from these, so the photos' file gives it again exactly."""
    out = {"val_area": [], "val_iou": [], "neg_area": []}
    for items, area in ((sel.val, out["val_area"]), (sel.neg, out["neg_area"])):
        for emb, lab, box in items:
            logits, _ = decode(model, emb, box, k)
            valid = lab != IGNORE
            mask = logits[valid] > 0
            area.append(round(float(mask.float().mean()), 6))
            if items is sel.val:
                out["val_iou"].append(round(float(hard_iou(mask, lab[valid] == 1)), 6))
    return out


def selection_score(photos: dict[str, list[float]], min_area_frac: float, beta: float) -> dict:
    """The epoch's metrics from `evaluate`'s photos (ML-47 D17, D18). score: F-beta with TP = the sum of the positives'
    IoU, FN = positives - TP and FP = negatives with a mask, a mask over at most `min_area_frac` being none. Beside it:
    the positives' mean IoU, how many of them have no mask, and the share of negatives with none (NaN without any)."""
    found = [a > min_area_frac for a in photos["val_area"]]
    masked = sum(a > min_area_frac for a in photos["neg_area"])
    n_pos, n_neg, b2 = len(found), len(photos["neg_area"]), beta ** 2
    tp = sum(iou for iou, f in zip(photos["val_iou"], found) if f)
    score = (1 + b2) * tp / ((1 + b2) * tp + b2 * (n_pos - tp) + masked)
    return {"val_miou": float(np.mean(photos["val_iou"])), "val_no_mask": n_pos - sum(found),
            "neg_select_empty": 1 - masked / n_neg if n_neg else math.nan, "score": score}


def load_init(model, path: Path, weights_sha256: str, cfg: RunConfig) -> dict:
    """--init (ML-16 D7): a fine-tuned decoder over these base weights, with this run's output and prompt, loaded
    into `model`; what the fingerprint and the card record of it."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    for key, want in (("base_weights_sha256", weights_sha256), ("output", cfg.seg_mask_select),
                      ("prompt", cfg.seg_prompt)):
        if ck.get(key) != want:
            raise ValueError(f"--init {path}: its {key} is {ck.get(key)!r}, this run's is {want!r}")
    model.mask_decoder.load_state_dict(ck["mask_decoder"])
    shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    return {"model": str(shown), "sha256": sha256_file(path)}


def train(seed: int, cfg: RunConfig, p: FtParams, rows: list[dict], name: str, init: Path | None = None,
          device: str = "cpu", helper: list[str] | None = None) -> dict:
    """The fine-tune, from the pretrained decoder or `init`'s (load_init), resumed from `name`'s slot when it holds
    this run's state (ResumeSlot). `device` runs the frozen encoder (Encoder; `helper`: another command for its
    helper, the tests')."""
    torch.manual_seed(seed)
    predictor, wsha = build_sam(p.weights)
    model = predictor.model
    init_ref = None if init is None else load_init(model, init, wsha, cfg)
    encoder = Encoder(model, p.weights, wsha, device, helper)
    try:
        return _train(seed, cfg, p, rows, name, model, encoder, wsha, init_ref)
    finally:
        encoder.close()


def _train(seed: int, cfg: RunConfig, p: FtParams, rows: list[dict], name: str, model, encoder: Encoder, wsha: str,
           init_ref: dict | None) -> dict:
    rng = np.random.default_rng(seed)
    frame = encoder.side
    slot = ResumeSlot(name, run_fingerprint(seed, name, cfg, p, rows, wsha, init_ref, card.fingerprint(encoder.card)))
    resume = slot.open()
    t0 = time.perf_counter()
    data, sel = TrainSet(rows, frame), Selection(rows, encoder)
    print(f"loaded {len(data.pos)} positives and {len(data.neg)} negatives to train on, encoded {len(sel.val)} + "
          f"{len(sel.neg)} validation photos: {time.perf_counter() - t0:.0f} s", flush=True)
    aug = build_augment(p.augment, seed)
    model.mask_decoder.train()
    for q in model.mask_decoder.parameters():
        q.requires_grad_(True)
    k = output_index(cfg.seg_mask_select)
    n_pos, n_neg = batch_split(data, p)
    steps = math.ceil(len(data.pos) / n_pos)
    opt = torch.optim.AdamW(model.mask_decoder.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p.epochs * steps, eta_min=p.lr_min)
    if resume is None:
        remove_tree(EPOCHS_ROOT / name)        # an earlier run's epochs of this name: two runs' never mix
        model.mask_decoder.eval()
        photos = [{"epoch": 0, **evaluate(model, sel, k)}]
        history = [{"epoch": 0, **selection_score(photos[0], p.select_min_area_frac, p.select_beta)}]
        print(f"seed {seed}: batch {n_pos}+{n_neg}, {steps} steps/epoch, point batches {p.point_share}; augment "
              f"{[t['transform'] for t in p.augment]}; epoch 0 {history[0]}", flush=True)
        best = dict(history[0], state={n: t.clone() for n, t in model.mask_decoder.state_dict().items()})
        start, resumed_at = 1, []
    else:
        model.mask_decoder.load_state_dict(resume["decoder"])
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["torch_rng"])
        rng.bit_generator.state = resume["numpy_rng"]
        aug.set_rng_state(resume["augment_rng"])
        history, best, photos = resume["history"], resume["best"], resume["photos"]
        start = resume["epoch"] + 1
        resumed_at = [*resume["resumed_at"], resume["epoch"] + 1]
        print(f"seed {seed}: resuming at epoch {resume['epoch'] + 1} from {slot.file} (best so far epoch "
              f"{best['epoch']}, score {best['score']:.4f})", flush=True)
    for epoch in range(start, p.epochs + 1):
        model.mask_decoder.train()
        t0 = time.perf_counter()
        sums = {"total": 0.0, "focal": 0.0, "dice": 0.0, "iou_mse": 0.0}
        point_steps = 0
        for s, (samples, with_points) in enumerate(
                epoch_batches(data, p, rng, aug, lambda sample: (encoder.frame(sample[0]), *sample[1:])), 1):
            point_steps += with_points
            opt.zero_grad()
            for embedding, lab, box in samples:
                lab = torch.from_numpy(lab)
                emb = embedding()
                points = None
                if with_points:
                    with torch.no_grad():
                        box_only, _ = decode(model, emb, box, k)
                    points = error_points(box_only, lab, int(rng.integers(1, p.max_points + 1)), rng)
                logits, iou = decode(model, emb, box, k, points)
                ls = losses(logits, iou, lab, p)
                (ls["total"] / len(samples)).backward()
                for key in sums:
                    sums[key] += float(ls[key].detach()) / len(samples) / steps
            opt.step()
            sched.step()
            if s % 10 == 0:
                print(f"  epoch {epoch} step {s}/{steps}  {time.perf_counter() - t0:.0f} s", flush=True)
        model.mask_decoder.eval()
        photos.append({"epoch": epoch, **evaluate(model, sel, k)})
        ev = selection_score(photos[-1], p.select_min_area_frac, p.select_beta)
        row = {"epoch": epoch, **{f"train_{a}": round(b, 5) for a, b in sums.items()}, "point_steps": point_steps, **ev,
               "lr": sched.get_last_lr()[0], "seconds": round(time.perf_counter() - t0, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)
        if ev["score"] > best["score"]:
            best = dict(ev, epoch=epoch, state={n: t.clone() for n, t in model.mask_decoder.state_dict().items()})
        encoder.check(f"epoch {epoch}")        # D12: before anything of this epoch is saved
        save_epoch(name, epoch, model.mask_decoder.state_dict(), wsha, cfg)     # before the slot: a resume has them all
        slot.save({"epoch": epoch, "decoder": model.mask_decoder.state_dict(),
                   "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "torch_rng": torch.get_rng_state(),
                   "numpy_rng": rng.bit_generator.state, "augment_rng": aug.rng_state(), "best": best,
                   "history": history, "photos": photos, "resumed_at": resumed_at})
    return {"seed": seed, "best": {a: b for a, b in best.items() if a != "state"}, "state": best["state"],
            "history": history, "photos": {"ids": sel.ids, "epochs": photos}, "weights_sha256": wsha, "k": k, "frame": frame, "resumed_at": resumed_at,
            "init": init_ref, "device": encoder.record()}


def write_model(res: dict, cfg: RunConfig, p: FtParams, labels: dict, name: str) -> Path:
    """The decoder, its card and its validation photos' results; `labels` is `label_set`'s."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / f"{name}.pt"
    torch.save(checkpoint(res["state"], res["weights_sha256"], cfg), out)
    card = {"name": name, "seed": res["seed"], "labels": labels["session"], "label_set": labels,
            "base_weights": p.weights, "base_weights_sha256": res["weights_sha256"], "init": res.get("init"),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "seg_ft": asdict(p),
            "seg_prompt": cfg.seg_prompt, "seg_mask_select": cfg.seg_mask_select, "frame": res["frame"],
            "frame_precision": np.dtype(FRAME_DTYPE).name, "albumentations": augment.version(),
            "chosen": res["best"], "history": res["history"], "threads": torch.get_num_threads(),
            "resumed_at": res["resumed_at"], "device": res["device"]}
    out.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    photos_file(out).write_text(photos_json(res["photos"]))
    return out


def photos_file(model: Path) -> Path:
    return model.with_name(f"{model.stem}_photos.json")


def photos_json(photos: dict) -> str:
    """{"ids": {role: [photo id]}, "epochs": [{"epoch", "val_area", "val_iou", "neg_area"}]}, each list in its role's
    order of ids; one line per epoch."""
    epochs = ",\n".join(json.dumps(e, separators=(",", ":")) for e in photos["epochs"])
    return f'{{"ids": {json.dumps(photos["ids"])},\n"epochs": [\n{epochs}\n]}}\n'


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train"])
    ap.add_argument("--labels", required=True, help="the labelling session (data/ml5_labels/<session>)")
    ap.add_argument("--seed", type=int, required=True, help="the fine-tune seed")
    ap.add_argument("--name", required=True, help="the model's name, models/seg/<name>.pt")
    ap.add_argument("--threads", type=int, required=True, help="torch.set_num_threads")
    ap.add_argument("--lr", type=float, help="overrides params.yaml seg_ft.lr for this run, one candidate's own stage "
                                             "(ML-9 D8); the card records the rate used")
    ap.add_argument("--init", type=Path, help="a fine-tuned decoder, models/seg/<model>.pt, to start from instead of the "
                                              "pretrained one (ML-16 D7); the card records it")
    ap.add_argument("--device", choices=card.DEVICES, default="cpu",
                    help="where the frozen encoder runs: cuda is bighome's GTX 770, by its helper (ML-46 D2)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    cfg = RunConfig.from_params_yaml()
    p = FtParams.from_config(cfg)
    if args.lr is not None:
        if not args.lr > 0:
            ap.error("--lr must be positive")
        p = replace(p, lr=args.lr)
    rows = label_rows(args.labels)
    init = None if args.init is None else (args.init if args.init.is_absolute() else REPO_ROOT / args.init)
    res = train(args.seed, cfg, p, rows, args.name, init=init, device=args.device)
    out = write_model(res, cfg, p, label_set(args.labels, rows), args.name)
    drop_slot(args.name)
    print(f"wrote {out.relative_to(REPO_ROOT)}: epoch {res['best']['epoch']}, score {res['best']['score']:.4f}")


if __name__ == "__main__":
    main()
