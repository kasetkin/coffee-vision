"""Classify new, unlabeled photos -- and refuse when the photo is outside what
the model was trained on.

**This file must mirror how the training/eval dataset builds patches.** It is the
inference half of the parity rule that the rest of the pipeline is built around:
whatever measurement training depends on has to run the same way here, or every
reported metric describes a lab that the field does not resemble. The previous
version of this file violated that rule outright -- it sized patches from a
`--scale-ratio` the *user* supplied, asking a person pointing a phone to know how
much to rescale for their camera. That is the fragility bean-unit sizing exists
to remove, and it predated the sizing change by five days without being updated.

So patches here are sized exactly as `MultiPhotoPatchDataset._extract_photo`
sizes them: bean pitch measured per photo by `bean_scale.estimate_bean_pitch`,
patch side = B * pitch with B log-uniform over the trained range, sampled inside
`compute_valid_region_rect`, stored at `patch_store_size` and then resized to
`patch_resize` by the eval transform. The two-step resize is deliberate -- going
straight to 224 from full resolution is not the same interpolation the model was
trained and scored on.

One refusal, because a wrong answer stated confidently is worse than no answer
(Phase 9: on an out-of-rig photo the model gave p=0.755 to a class that was
wrong, and flipped to a different wrong class under a 15% brightness change):

**Out-of-distribution.** Penultimate-embedding distance to the nearest
   training-class centroid, normalized by that class's own spread. Phase 9
   measured 0.97 mean / 1.24 max over held-out training photos against 1.92-1.94
   for a photo from an unseen rig, and softmax confidence was *useless* at this
   (0.97 on a good photo, indistinguishable from in-distribution 0.997). Needs a
reference file from `build_ood_reference.py`; without one this guard is
reported as unavailable rather than silently skipped.

There was a second refusal here until 2026-09-03 -- a framing/scale guard that
refused when the frame could not supply patches in the trained bean range. It
was removed because it could not fire: `beans_across` has a hard floor of
`2.055 * _K_LO` = 8.22 while its thresholds sat at 4.0 and 7.0, so every branch
below OK was unreachable, and there was no too-far bound at all. Measured over
15 photos on 5 rigs it returned OK every time. Deleting it changed no behaviour;
keeping it meant this docstring advertised a refusal that had never once
happened. `beans_across` is still measured per photo and carried in the diag
dict (and logged per request by the web service) so a future guard can be built
from the real distribution rather than from theory, which is what made the
original unreachable. Design work: docs/scale_guard_plan.md.

**A too-far photo therefore gets a confident answer with no framing warning.**
That was already true while the dead guard was in place; the OOD check and the
tray-crop detector are partial backstops, but this is "no worse than before",
not "handled".
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from coffeecv import model_io
from coffeecv.bean_scale import estimate_bean_pitch, pitch_kwargs
from coffeecv.class_list import load_classes
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.crop_tray import locate_bean_crop
from coffeecv.geometry import (compute_valid_region_rect, sample_bean_unit_patch_boxes,
                              sample_masked_bean_unit_boxes)
from coffeecv.photo_io import load_rgb_image

# torch is imported only by the PyTorch model's functions (load_model, forward_with_embeddings, TorchClassifier,
# embedding_dim_of): the web service runs its models on LiteRT and imports no torch (ticket ML-7 D5 (b)).

# Appended to config_for_checkpoint's source description for a config written before ticket ML-1.
LEGACY_CONFIG_NOTE = (" [pre-ML-1 config: `train_rigs` read as `train_capture_dirs`; trained on the old "
                      "per-camera photo split, which splits recomputed now do not reproduce]")

# Phase 10's calibration: above the 1.24 in-distribution maximum, below the 1.92
# observed on a genuinely out-of-rig photo. Recorded as a number with a basis
# rather than a tuned constant -- one positive example is thin evidence, so the
# margin is reported alongside every verdict.
OOD_THRESHOLD = 1.4
# The linear probe refuses above its own decision boundary, P(not beans) > P(beans), fixed (ADR 0016,
# ticket ML-5 D9): not read from the probe file, whose `threshold` field only records it.
PROBE_THRESHOLD = 0.5


def grayscale_like_training(rgb: np.ndarray) -> np.ndarray:
    """The exact luminance conversion `_extract_photo` feeds to the estimator.

    Spelled out rather than delegated to cv2/PIL because the pitch estimate is a
    parity-critical quantity: a different set of luma weights would shift it, and
    a shifted pitch silently rescales every patch relative to training.
    """
    gray = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    return gray.astype(np.uint8)


def reference_path_for(checkpoint: Path) -> Path:
    """Where this checkpoint's OOD reference lives: beside it, named after it.

    Phase 10's requirement was that the guard travels with the model, and a fixed
    global path cannot do that -- it would leave one file to be silently
    overwritten by whichever checkpoint was processed last, which is how a guard
    ends up describing weights nobody is running. Deriving the path also means a
    reference for a transient `outputs/` checkpoint lands under the gitignored
    outputs tree, while one built for a shipped `models/*.pt` sits next to it and
    gets committed alongside.
    """
    return checkpoint.with_suffix(".ood_reference.json")


def embedding_dim_of(head) -> int:
    """Width of the vector this model feeds its classifier: the final Linear's in_features. That vector
    is the embedding every OOD artifact (reference, probe) lives in."""
    import torch
    *_, last = (m for m in head.modules() if isinstance(m, torch.nn.Linear))
    return last.in_features


def _check_embedding_dim(kind: str, path: Path, artifact: dict, embedding_dim: int | None) -> None:
    dim = artifact.get("embedding_dim")
    if embedding_dim is not None and dim is not None and dim != embedding_dim:
        raise SystemExit(
            f"OOD {kind} {path} is {dim}-d but this model emits {embedding_dim}-d embeddings; "
            f"rebuild it for these weights.")


def load_ood_reference(checkpoint: Path, embedding_dim: int | None = None,
                       explicit: Path | None = None) -> dict | None:
    """Load and check the centroid reference beside a checkpoint, or None if there is none.

    The one loader for every caller (webapp, infer main, ood_eval): a reference built from other
    weights gives wrong-but-plausible refusals, and one of another width a shape error on every
    request. Both are refused here, at load -- in the webapp that is import time, so a bad deploy
    fails to boot instead of answering 500s.
    """
    path = explicit or reference_path_for(checkpoint)
    if not path.exists():
        return None
    ref = json.loads(path.read_text())
    if ref.get("checkpoint_sha") and ref["checkpoint_sha"] != _sha(checkpoint):
        raise SystemExit(
            f"OOD reference {path} was built from a different checkpoint "
            f"({ref['checkpoint_sha']} vs {_sha(checkpoint)}). Centroids live in the embedding space of "
            f"one specific set of weights and mean nothing against another -- rebuild it with "
            f"`python -m coffeecv.build_ood_reference --checkpoint {checkpoint}`.")
    _check_embedding_dim("reference", path, ref, embedding_dim)
    return ref


def probe_path_for(checkpoint: Path) -> Path:
    """Where this checkpoint's OOD probe lives: beside it, named after it.

    Same rule as `reference_path_for`, for the same reason -- a probe is a single
    direction in one specific embedding space, so against different weights its
    output is not wrong so much as meaningless. Unlike the reference, this file
    is optional: absent it, the guard falls back to the centroid metric that
    shipped in Phase 10, so an older checkpoint keeps behaving exactly as it did.
    """
    return checkpoint.with_suffix(".ood_probe.json")


def load_ood_probe(checkpoint: Path, explicit: Path | None = None,
                   embedding_dim: int | None = None) -> dict | None:
    """Load and sha-check the probe beside a checkpoint, or None if there is none.

    Refuses a mismatched pairing rather than falling back quietly: a probe from
    other weights produces confident, plausible, meaningless numbers, and
    silently degrading to the centroid metric would hide that the operator
    thinks they deployed something they did not.
    """
    path = explicit or probe_path_for(checkpoint)
    if not path.exists():
        return None
    probe = json.loads(path.read_text())
    if probe.get("checkpoint_sha") and probe["checkpoint_sha"] != _sha(checkpoint):
        raise SystemExit(
            f"OOD probe {path} was fitted on a different checkpoint "
            f"({probe['checkpoint_sha']} vs {_sha(checkpoint)}); refit it with "
            f"`python -m coffeecv.fit_ood_probe --checkpoint {checkpoint}`.")
    _check_embedding_dim("probe", path, probe, embedding_dim)
    probe["_path"] = str(path)
    return probe


def probe_score(embeddings: np.ndarray, probe: dict) -> float:
    """P(not beans) for one photo: per-patch logistic, then mean over patches.

    Deliberately the whole scoring path, so `fit_ood_probe` can import *this*
    function to calibrate against rather than reimplementing the arithmetic --
    a threshold calibrated against slightly different pooling than production
    applies is a threshold for a statistic nobody computes.
    """
    mu = np.asarray(probe["mu"], dtype=np.float64)
    sd = np.asarray(probe["sd"], dtype=np.float64)
    w = np.asarray(probe["w"], dtype=np.float64)
    z = ((embeddings - mu) / sd) @ w[:-1] + w[-1]
    return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))))


def classes_path_for(checkpoint: Path) -> Path:
    """Where this checkpoint's frozen class list lives: beside it, named after it.

    dataset/classes.txt is expected to grow over time as new bean types are
    added ahead of the next training run, but a shipped checkpoint's classifier
    head is a fixed size -- it must keep reading the class list it was trained
    against, not whatever classes.txt says today (that would size the head
    wrong and crash `load_state_dict`, or worse, silently misalign class ids).
    Same reasoning as `reference_path_for`: the artifact that defines a
    checkpoint's output space has to travel with the checkpoint, not live at
    one global path every checkpoint shares. Falls back to
    `cfg.classes_file` (the live file) in `config_for_checkpoint` below when no
    snapshot exists beside a checkpoint -- true for every checkpoint shipped
    before this snapshot convention existed.
    """
    return checkpoint.with_suffix(".classes.txt")


# Ticket ML-40 D14: what a shipped classifier's card may change about how it serves, over its training_config: the
# segmenter and its threshold, together. training_config stays the record of how the head was fitted.
SERVING_KEYS = frozenset({"seg_decoder", "seg_decoder_sha256", "seg_min_area_frac"})


def serving_block(block: dict, card: Path) -> dict:
    """A card's `serving` block, checked: exactly SERVING_KEYS, so a segmenter never serves without its hash and
    threshold, and nothing else about the fitted model is overridden."""
    if set(block) != SERVING_KEYS:
        raise ValueError(f"{card}: the serving block must name exactly {sorted(SERVING_KEYS)}, not {sorted(block)}")
    return dict(block)


# The verdict of a photo whose top class is withheld (ticket ML-43 D13); webapp.app answers it no_answer.
NO_ANSWER = "NO ANSWER (withheld class)"


def check_withheld(withheld: list[str], class_ids: list[str], where: str) -> frozenset[str]:
    """`withheld` as a set, refused (ValueError naming `where`) if an id repeats, is not among `class_ids`, or the
    ids cover every class, so nothing would be answered. Shared by fit_frozen_head's --withhold, which writes a card,
    and withheld_classes_for, which reads one, so a card the first writes the second loads (ticket ML-43 D13)."""
    unknown = sorted(set(withheld) - set(class_ids))
    if unknown:
        raise ValueError(f"{where}: withheld_classes {unknown} are not among the head's classes {class_ids}")
    if len(set(withheld)) != len(withheld):
        raise ValueError(f"{where}: withheld_classes {withheld} name a class twice")
    if set(withheld) >= set(class_ids):
        raise ValueError(f"{where}: withheld_classes {withheld} withhold every class, so nothing would be answered")
    return frozenset(withheld)


def withheld_classes_for(checkpoint: Path, class_ids: list[str]) -> frozenset[str]:
    """The classes this checkpoint's head keeps but serving never answers (ticket ML-43 D13): its card's
    `withheld_classes`, written by `fit_frozen_head --ship --withhold`. A card without the key, or no card, withholds
    nothing. A withheld id the head does not output, or all of them, is refused here, at load, rather than
    silently withholding nothing (or everything) per request. `classify_segmented` applies it."""
    card = checkpoint.with_suffix(".json")
    withheld = (json.loads(card.read_text()) if card.exists() else {}).get("withheld_classes") or []
    return check_withheld(withheld, class_ids, str(card))


def config_for_checkpoint(checkpoint: Path, explicit: str | None) -> tuple[RunConfig, str]:
    """The config that *this checkpoint* was trained with, not whatever params.yaml
    happens to say now.

    params.yaml is a moving target -- it is rewritten per fold during a sweep and
    reset to the adopted values afterwards -- so pairing it with a checkpoint from
    some earlier run silently mismatches patch geometry, and patch geometry is the
    one thing inference must get right. Each run archives its own config.json
    beside its outputs, so prefer that when it is sitting next to the checkpoint.

    `classes_file` is overridden separately, below, to a frozen snapshot beside
    the checkpoint when one exists -- see `classes_path_for`.

    A config that records its `class_ids` must still read them from that class list. A run archives
    `classes_file` as a path, not its content, so after classes.txt changed format (ticket ML-3) a
    pre-ML-3 run rebuilt at a later commit would read countries where it was fitted on folder ids. That
    is refused, naming the commit to rebuild it from.
    """
    card = checkpoint.with_suffix(".json")          # shipped model: models/<name>.json
    run_cfg = checkpoint.parent.parent / "config.json"  # live run: outputs/config.json
    if explicit:
        raw, source = json.load(open(explicit)), explicit
    elif card.exists():
        # A shipped model carries its own card, and the card's training_config is
        # the authoritative record of how it was fitted -- the model travels out of
        # this repo, so it cannot depend on a params.yaml it will not have.
        # Its `serving` block, if any (ML-40 D14), is the segmenter it serves with now.
        card_json = json.load(open(card))
        raw, source = card_json.get("training_config", {}), f"{card} (training_config)"
        if "serving" in card_json:
            raw, source = {**raw, **serving_block(card_json["serving"], card)}, f"{source} + serving"
    elif run_cfg.exists():
        raw, source = json.load(open(run_cfg)), str(run_cfg)
    else:
        raw, source = None, "params.yaml (no config found beside the checkpoint)"

    if raw is None:
        cfg = RunConfig.from_params_yaml()
    else:
        # Ticket ML-1 (D4, 2026-09-29) renamed `train_rigs` to `train_capture_dirs`. Every card and
        # config.json written before then -- both deployed models' included -- says `train_rigs`, and
        # the filter below would drop it as unknown and silently fall back to the default dirs (so
        # build_ood_reference on an old model would read the wrong photos). This is the one place the
        # old name is accepted; RunConfig.from_params_yaml stays strict. The source string says so,
        # because such a checkpoint was also trained on the pre-ML-1 per-camera photo split, which
        # the current code no longer reproduces (see ood_eval.id_photos).
        if "train_rigs" in raw and "train_capture_dirs" not in raw:
            raw = {**raw, "train_capture_dirs": raw["train_rigs"]}
            source += LEGACY_CONFIG_NOTE
        known = RunConfig.__dataclass_fields__
        cfg = RunConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                           for k, v in raw.items() if k in known})

    frozen_classes = classes_path_for(checkpoint)
    if frozen_classes.exists():
        # Absolute rather than relative-to-REPO_ROOT: `checkpoint` itself may be
        # relative (e.g. the CLI's default) or absolute, and every consumer joins
        # this back onto REPO_ROOT, which pathlib resolves to the right-hand side
        # unchanged when it's already absolute -- so resolving here is safe either way.
        cfg = replace(cfg, classes_file=str(frozen_classes.resolve()))
    recorded = (raw or {}).get("class_ids")
    if recorded is not None:
        now = list(load_classes(REPO_ROOT / cfg.classes_file).keys)
        if now != list(recorded):
            commit = ((raw or {}).get("env") or {}).get("git_commit") or "the commit that wrote it"
            raise ValueError(f"{source} was fitted on classes {list(recorded)}, but {cfg.classes_file} now "
                             f"reads as {now}: rebuild it at {commit}, not at this commit")
    return cfg, source


def load_model(checkpoint: Path, model_name: str, num_classes: int):
    """(model, head_module) for any checkpoint this project ships: a frozen DINO checkpoint, a head plus the
    identity of the backbone it was fitted on (coffeecv.dino_classifier). Its head is the Linear the model calls,
    so forward_with_embeddings' pre-hook captures the readout vector."""
    from coffeecv.dino_classifier import is_frozen_model, load_frozen_checkpoint
    if not is_frozen_model(model_name):
        raise ValueError(f"{checkpoint}: model_name {model_name!r} is not a frozen backbone. The fine-tuned "
                         f"{model_name} path (train_baseline, coffeecv/model.py) was removed on 2026-10-20; to "
                         f"run such a checkpoint, check out a commit before then.")
    model = load_frozen_checkpoint(checkpoint, model_name, num_classes).eval()
    return model, model.head


def inference_tta_for(checkpoint: Path, model_name: str) -> bool:
    """Whether this checkpoint is served with dihedral TTA: its card's `inference_defaults.tta`, off without one.

    A per-model property, not a global switch. The retired ResNet18 cards said yes (+0.0235, 8x cost). A frozen
    ViT-B/16 says no: 8 views x 40 patches is ~46 s per photo on the production VM (plan §6.2), and TTA for the
    frozen head is unmeasured (Screen D).
    """
    card = checkpoint.with_suffix(".json")
    if card.exists():
        tta = (json.loads(card.read_text()).get("inference_defaults") or {}).get("tta")
        if tta is not None:
            return bool(tta)
    return False


def forward_with_embeddings(model, head, tensors, batch_size: int = 32,
                            tta: bool = False, return_logits: bool = False):
    """(probs, embeddings) in one pass.

    The embedding is the head's *input* -- the backbone's readout, 1536-d for the
    ViT-B/16 cls_mean head -- captured with a pre-hook rather than by rebuilding the model
    headless, so the thing measured is exactly what this checkpoint feeds its
    classifier and cannot drift from it.

    With `tta`, probabilities are averaged over the 8 dihedral orientations. This
    is not a generic trick bolted on: training samples exactly this group
    (RandomRightAngleRotation + both flips), so averaging over it at inference
    asks the model the same question in the orientations it was taught are
    equivalent, and averages away the disagreement it should not have had.
    Measured on this repo's own folds it is worth +0.0235 cross-rig macro-F1 for
    8x inference cost and no retraining.

    **Embeddings always come from the untransformed pass**, even under TTA. The
    OOD reference defines a specific embedding space built from plain forward
    passes; averaging embeddings over orientations would move points inside that
    space and silently invalidate every distance measured against it.
    """
    import torch
    import torch.nn.functional as F

    captured: list[torch.Tensor] = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = head.register_forward_pre_hook(hook)
    try:
        probs, logits = [], []
        with torch.no_grad():
            for i in range(0, len(tensors), batch_size):
                out = model(tensors[i:i + batch_size])
                logits.append(out.cpu().numpy())
                probs.append(F.softmax(out, dim=1).cpu().numpy())
    finally:
        handle.remove()
    probs = np.concatenate(probs, axis=0)
    # From the untransformed pass, for the same reason the embeddings are: softmax
    # is shift-invariant, so the magnitude an energy score reads is destroyed by
    # `probs` and cannot be recovered from it afterwards.
    raw_logits = np.concatenate(logits, axis=0)
    embeds = torch.cat(captured).numpy()

    if tta:
        acc = probs.copy()
        n = 1
        for k in range(4):
            for flip in (False, True):
                if k == 0 and not flip:
                    continue  # the identity, already accumulated above
                out = []
                for i in range(0, len(tensors), batch_size):
                    b = torch.rot90(tensors[i:i + batch_size], k, dims=(2, 3))
                    if flip:
                        b = torch.flip(b, dims=(3,))
                    with torch.no_grad():
                        out.append(F.softmax(model(b), dim=1).cpu().numpy())
                acc += np.concatenate(out, axis=0)
                n += 1
        probs = acc / n
    if return_logits:
        return probs, embeds, raw_logits
    return probs, embeds


class TorchClassifier:
    """A PyTorch model behind the interface classify_one calls, as coffeecv.litert.LiteRtClassifier is for
    serving: model_io.eval_patch arrays in, (probabilities, embeddings) out, through forward_with_embeddings."""

    def __init__(self, model, head):
        self.model, self.head = model, head
        self.embedding_dim = embedding_dim_of(head)

    def probs_and_embeddings(self, x: np.ndarray, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
        import torch
        return forward_with_embeddings(self.model, self.head, torch.from_numpy(x), tta=tta)


def crop_to_bean_region(rgb: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """Crop `rgb` to the detected bean-filled region -- the live-inference
    mirror of the offline crop stage (coffeecv.crop_session, driven by
    coffeecv.crop_tray; retired in ticket ML-3 P2b) that a tray-heuristic
    model's training data went through before training ever saw it. Returns (possibly
    cropped rgb, crop_info): crop_info is None for passthrough (no tray
    found -- the common, correct outcome for a frame-filling photo, same as
    pixel_cam/sony_cam's raw captures), or a dict describing the crop.

    BGR conversion happens here, once: locate_tray_rough's texture stage
    reads the wrong luma weights if fed RGB unconverted (verified: mean abs
    diff 15.9/255 on a real photo), so this must run before locate_bean_crop,
    not be left to it.
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result = locate_bean_crop(bgr)
    if result is None:
        return rgb, None
    x, y, w, h = result.box
    info = {"box": [x, y, w, h], "needs_review": result.needs_review, "note": None}
    if result.needs_review:
        info["note"] = (
            "A tray/background region was found and cropped out, but the framing was "
            "unusual enough that the crop's confidence is lower than normal. Not "
            "refused -- the sampled patches may include a thin sliver of background "
            "or miss a few edge beans.")
    return rgb[y:y + h, x:x + w], info


@functools.lru_cache(maxsize=2)
def _segmenter(p):
    from coffeecv.segment_beans import BeanSegmenter
    return BeanSegmenter(p)


def segmenter_for(cfg: RunConfig):
    """The segmenter a crop_method "segment" checkpoint was trained with (its config's seg_* fields), loaded
    once per process. Imported lazily, so a tray-heuristic model never loads, or ships, the segmenter."""
    from coffeecv.segment_beans import seg_params
    return _segmenter(seg_params(cfg))


def _segment(rgb: np.ndarray, cfg: RunConfig, segmenter=None):
    """`segment_and_crop` and its crop_info, shaped like `crop_to_bean_region`'s (None when the whole photo is
    used). `segmenter` is the caller's BeanSegmenter (the web service's runs on LiteRT); None is
    `segmenter_for(cfg)`, PyTorch's."""
    from coffeecv.segment_beans import segment_and_crop
    crop = segment_and_crop(rgb, segmenter or segmenter_for(cfg))
    i = crop.info
    return crop, None if i["fallback"] else {"box": i["box"], "needs_review": False, "note": None}


def segment_bean_region(rgb: np.ndarray, cfg: RunConfig, skip_crop: bool = False, segmenter=None):
    """Ticket ML-2 §3 steps 2-3 live: `segment_and_crop`, the function the segcrop training stage runs.
    Returns (rgb to sample from, its bean mask or None, crop_info, diagnostics). crop_info is shaped like
    `crop_to_bean_region`'s: None when the whole photo is used.

    The mask is None on a D18 fallback (empty or tiny mask: the whole original photo, unfilled, every patch
    accepted) and on skip_crop, the user's override, which now means exactly that fallback, chosen by hand;
    the segmenter does not run then, so its diagnostics are None."""
    return _segment_region(rgb, cfg, skip_crop, segmenter)[:4]


def _segment_region(rgb: np.ndarray, cfg: RunConfig, skip_crop: bool, segmenter):
    """`segment_bean_region`'s four values, then the whole photo's bool bean mask from the same segmentation, or
    None when the whole photo is used (a D18 fallback, skip_crop): what the web app's preview draws (OPS-6 D7)."""
    if skip_crop:
        return rgb, None, None, {"mask_area_frac": None, "bean_frac_in_crop": None, "retained_frac": None,
                                 "seg_fallback": None, "seg_mask_empty": None}, None
    crop, crop_info = _segment(rgb, cfg, segmenter)
    i = crop.info

    def r4(x):
        return None if x is None else round(x, 4)

    return crop.rgb, crop.mask, crop_info, {
        "mask_area_frac": r4(i["mask_area_frac"]), "bean_frac_in_crop": r4(i["bean_frac_in_crop"]),
        "retained_frac": r4(i["retained_frac"]), "seg_fallback": i["fallback"],
        "seg_mask_empty": i["mask_area_frac"] == 0,      # unrounded: ood_eval's empty-mask rate (ML-5 D9)
    }, None if i["fallback"] else crop.photo_mask


@dataclass(frozen=True)
class SegmentedPhoto:
    """A photo decoded and its bean region found, once (ticket OPS-7 P1): what `segment_photo` gives
    `classify_segmented`, and what the web app's /analyze builds its preview from in between."""
    photo: np.ndarray                  # the whole decoded photo, RGB uint8
    rgb: np.ndarray                    # what patches are sampled from: the crop, or the whole photo
    mask: np.ndarray | None            # bool, aligned with `rgb`; None = every patch accepted
    photo_mask: np.ndarray | None      # bool, aligned with `photo`: the bean region, None when the whole photo is used
    crop_info: dict | None             # crop_to_bean_region's shape: None when the whole photo is used
    seg_diag: dict                     # segmenter models only (ML-2), else empty
    timing_ms: dict                    # decode, crop_detect

    @property
    def seg_fallback(self) -> bool:
        """ML-2 D18's whole-photo fallback fired (never on skip_crop, where the segmenter does not run)."""
        return bool(self.seg_diag.get("seg_fallback"))


def segment_photo(path: Path, cfg: RunConfig, skip_crop: bool = False, segmenter=None) -> SegmentedPhoto:
    """Decode the photo and find its bean region: the first half of `patches_for_photo`. Raises
    `load_rgb_image`'s ValueError / OSError on a photo it cannot read.

    skip_crop is a user override, not an automatic decision: the live crop
    detector is a heuristic (coffeecv.crop_tray.locate_bean_crop), and a
    person looking at the framing preview may see a box they don't trust --
    this lets them fall back to the pre-crop-fix behavior (whole frame, same
    as an undetected passthrough) for that one photo, deliberately, rather
    than silently living with a bad detection.

    A crop_method "segment" checkpoint finds the bean region with the segmenter instead
    (`segment_bean_region`), once: the crop to sample from and the whole photo's mask come from the same
    segmentation."""
    t0 = time.monotonic()
    photo = load_rgb_image(path)
    return segment_decoded(photo, cfg, skip_crop, segmenter, decode_ms=round((time.monotonic() - t0) * 1000))


def segment_decoded(photo: np.ndarray, cfg: RunConfig, skip_crop: bool = False, segmenter=None,
                    decode_ms: int | None = None) -> SegmentedPhoto:
    """`segment_photo` on a photo already decoded by `load_rgb_image` (`decode_ms` is how long that took): for a
    caller that has to tell a photo it cannot read from an error after the decode, as the web app's /analyze
    does (a 400 against a 500)."""
    t1 = time.monotonic()
    rgb, crop_info, mask, photo_mask, seg_diag = photo, None, None, None, {}
    if cfg.crop_method == "segment":
        rgb, mask, crop_info, seg_diag, photo_mask = _segment_region(photo, cfg, skip_crop, segmenter)
    elif cfg.crop_method != "tray_heuristic":
        raise ValueError(f"unknown crop_method {cfg.crop_method!r}")
    elif not skip_crop:
        rgb, crop_info = crop_to_bean_region(photo)
    t2 = time.monotonic()
    return SegmentedPhoto(photo, rgb, mask, photo_mask, crop_info, seg_diag,
                          {"decode": decode_ms, "crop_detect": round((t2 - t1) * 1000)})


def patches_for_photo(path: Path, cfg: RunConfig, n_patches: int, seed_key: list[int],
                       skip_crop: bool = False, segmenter=None):
    """Sample patches the way training does. Returns (patches, diagnostics): `segment_photo`, then
    `sample_patches`."""
    return sample_patches(segment_photo(path, cfg, skip_crop, segmenter), cfg, n_patches, seed_key)


def sample_patches(seg: SegmentedPhoto, cfg: RunConfig, n_patches: int, seed_key: list[int]):
    """The second half of `patches_for_photo`: the bean pitch and the patches, sampled the way training does.
    Returns (patches, diagnostics); raises ValueError when the pitch cannot be measured.

    A crop_method "segment" checkpoint places patches by the D17 rule against its mask, as its training
    pools did (dataset.MultiPhotoPatchDataset with bean_share_rule)."""
    rgb, mask, seg_diag = seg.rgb, seg.mask, dict(seg.seg_diag)
    decoded_h, decoded_w = seg.photo.shape[:2]
    segment = cfg.crop_method == "segment"
    h, w = rgb.shape[:2]
    region = compute_valid_region_rect(h, w, cfg.safety_margin)
    pitch = estimate_bean_pitch(grayscale_like_training(rgb), **pitch_kwargs(cfg))

    rng = np.random.default_rng(seed_key)
    if segment:
        boxes, clamped, below = sample_masked_bean_unit_boxes(
            rng, region, n_patches, pitch, cfg.patch_beans_min, cfg.patch_beans_max, mask,
            cfg.patch_min_bean_share, cfg.patch_max_attempts_factor, 0.0)
        seg_diag["patches_below_share"] = below
    else:
        boxes, clamped = sample_bean_unit_patch_boxes(
            rng, region, n_patches, pitch, cfg.patch_beans_min, cfg.patch_beans_max,
            # Rotation jitter is a *training* augmentation; eval splits never get it,
            # so neither does inference.
            0.0,
        )

    patches = []
    for box, angle, side in boxes:
        patch = Image.fromarray(rgb[box.y0:box.y1, box.x0:box.x1])
        if cfg.patch_store_size and patch.size[0] != cfg.patch_store_size:
            patch = patch.resize((cfg.patch_store_size, cfg.patch_store_size), Image.BILINEAR)
        patches.append(patch)

    room = min(region.width, region.height)
    return patches, {
        "crop": seg.crop_info,
        "bean_pitch_px": round(pitch, 1),
        # How many beans span the usable short side -- the quantity that decides
        # whether the trained patch range is reachable at all in this frame.
        "beans_across": round(room / pitch, 2),
        "patches_clamped": clamped,
        "clamp_rate": round(clamped / max(len(boxes), 1), 3),
        "decoded_wh": [decoded_w, decoded_h],
        # Diagnostic only, for the web service's request logging -- never used
        # for any pass/fail decision, so it can't become a parity concern.
        # crop_detect is the bean-region step of either crop_method (segmenter + fill + crop).
        "timing_ms": dict(seg.timing_ms),
        # Segmenter only (ML-2): mask_area_frac, bean_frac_in_crop, retained_frac, seg_fallback
        # (D18) and patches_below_share (D17). Logged per request; nothing gates on them (D9).
        **seg_diag,
    }


def sig12(x: float) -> float:
    """x kept to 12 significant digits. OOD scores are reported and logged at this precision rather than
    rounded to a few decimals: in a frozen ViT's space most genuine photos score below 1e-4 on the probe,
    and a fixed 4-decimal rounding logged them all as 0.0 -- and fed the rounded value to the threshold
    comparison. 12 significant digits keeps the whole float32-derived value and nothing spurious."""
    return float(f"{float(x):.12g}")


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Per-patch free energy, `-T * logsumexp(logits / T)`.

    Sign convention matches `ood_scores` below -- larger means more
    out-of-distribution -- because the OOD literature is split on which way round
    to report this and a mixed convention inside one codebase is a bug waiting to
    happen. Unlike softmax confidence, this keeps the overall logit magnitude that
    the softmax normalises away, which is the part that carries "the model finds
    nothing here it recognises".
    """
    z = logits / temperature
    m = z.max(axis=1, keepdims=True)
    return -temperature * (m[:, 0] + np.log(np.exp(z - m).sum(axis=1)))


def knn_score(embeddings: np.ndarray, ref_embeddings: np.ndarray, k: int = 5) -> np.ndarray:
    """Per-patch distance to its k-th nearest training patch.

    Non-parametric, so unlike a centroid it makes no assumption that a class is a
    single blob -- a class shot on four different cameras is not one blob, which
    is exactly the shape this dataset has. Brute force: at a few thousand stored
    embeddings the pairwise matrix is small and an index would be a dependency
    with nothing to buy it.
    """
    d = np.linalg.norm(embeddings[:, None, :] - ref_embeddings[None, :, :], axis=2)
    k = min(k, d.shape[1])
    return np.partition(d, k - 1, axis=1)[:, k - 1]


def mahalanobis_scores(embeddings: np.ndarray, ref: dict, precision: np.ndarray) -> np.ndarray:
    """Per-patch Mahalanobis distance to the nearest class centroid.

    Shared (tied) covariance across classes, per Lee et al. 2018, not one
    covariance per class: a 1536-d covariance needs far more independent samples
    per class than ~200 photos give, and patches from one photo are not
    independent of each other. Pooling the classes is what makes the estimate
    stand up at this sample size.
    """
    cids = sorted(ref["classes"])
    cents = np.array([ref["classes"][c]["centroid"] for c in cids])
    diff = embeddings[:, None, :] - cents[None, :, :]
    d2 = np.einsum("ncd,de,nce->nc", diff, precision, diff)
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))


def shared_precision(train_embeddings: np.ndarray, labels: np.ndarray,
                      shrinkage: float = 0.1) -> np.ndarray:
    """Inverse of the within-class covariance, pooled over classes.

    Shrunk toward a scaled identity before inversion because even the pooled
    estimate is only borderline well-conditioned at 512 dimensions, and an
    unshrunk inverse would amplify whichever directions happen to be thinnest in
    this particular sample.
    """
    centred = np.concatenate([train_embeddings[labels == c] - train_embeddings[labels == c].mean(axis=0)
                              for c in np.unique(labels)])
    cov = np.cov(centred, rowvar=False)
    cov = (1 - shrinkage) * cov + shrinkage * np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
    return np.linalg.pinv(cov)


def ood_scores(embeddings: np.ndarray, ref: dict) -> tuple[np.ndarray, list[str]]:
    """Per-patch distance to the nearest class centroid, in units of that class's spread."""
    cids = sorted(ref["classes"])
    cents = np.array([ref["classes"][c]["centroid"] for c in cids])
    spreads = np.array([ref["classes"][c]["spread"] for c in cids])
    d = np.linalg.norm(embeddings[:, None, :] - cents[None, :, :], axis=2) / spreads[None, :]
    nearest = d.argmin(axis=1)
    return d.min(axis=1), [cids[i] for i in nearest]


def classify_one(path: Path, cfg: RunConfig, class_ids: list[str], class_labels: dict[str, str],
                  classifier, ref: dict | None, n_patches: int = 40,
                  seed_key: list[int] | None = None, tta: bool = True,
                  skip_crop: bool = False, probe: dict | None = None,
                  ood_method: str = "auto", segmenter=None, withheld: frozenset[str] = frozenset()) -> dict:
    """Classify a single photo. One call = exactly one iteration of the CLI's batch
    loop below, extracted so the CLI and any other caller (the web service) are
    provably running one code path rather than two that can silently drift
    -- the same parity concern this whole file exists for.

    No printing here -- that's presentation, kept in `_print_cli_verdict` below so a
    non-CLI caller isn't stuck with stdout lines meant for a terminal.

    `classifier` is a TorchClassifier or the web service's coffeecv.litert.LiteRtClassifier; `segmenter` likewise
    the BeanSegmenter it runs (None: segmenter_for(cfg)).

    Two steps, `segment_photo` then `classify_segmented`, which the web app's /analyze runs one at a time with
    the preview sent in between (ticket OPS-7 R3), so the two callers still run one code path.
    """
    try:
        seg = segment_photo(path, cfg, skip_crop=skip_crop, segmenter=segmenter)
    except (ValueError, OSError) as exc:
        return {"verdict": "REFUSED (unmeasurable)", "error": str(exc)}
    return classify_segmented(seg, cfg, class_ids, class_labels, classifier, ref, n_patches=n_patches,
                              seed_key=seed_key, tta=tta, probe=probe, ood_method=ood_method, withheld=withheld)


def classify_segmented(seg: SegmentedPhoto, cfg: RunConfig, class_ids: list[str], class_labels: dict[str, str],
                       classifier, ref: dict | None, n_patches: int = 40, seed_key: list[int] | None = None,
                       tta: bool = True, probe: dict | None = None, ood_method: str = "auto",
                       withheld: frozenset[str] = frozenset()) -> dict:
    """`classify_one`'s second step, on a photo `segment_photo` has decoded and segmented: the patches, the model
    and the OOD guard. A photo whose bean pitch cannot be measured is "REFUSED (unmeasurable)", as in
    `classify_one`.

    `withheld` (`withheld_classes_for`, ticket ML-43 D13) are classes the head keeps but is never to answer. After
    the OOD guard, which decides first, a photo whose top class is withheld gets "NO ANSWER (withheld class)", its
    full ranked list kept for the logs; any other photo's ranked list leaves them out, the rest renormalized to
    sum to 1."""
    if seed_key is None:
        seed_key = [42, 0]

    try:
        patches, diag = sample_patches(seg, cfg, n_patches, seed_key)
    except (ValueError, OSError) as exc:
        return {"verdict": "REFUSED (unmeasurable)", "error": str(exc)}

    # beans_across stays in the diag (and is logged per request by the web
    # service) even though nothing gates on it -- see the module docstring.
    entry = {**diag}

    x = np.stack([model_io.eval_patch(p, cfg.patch_resize) for p in patches])
    t_infer0 = time.monotonic()
    probs, embeds = classifier.probs_and_embeddings(x, tta=tta)
    entry["timing_ms"]["inference"] = round((time.monotonic() - t_infer0) * 1000)
    mean = probs.mean(axis=0)
    ranked = sorted(zip(class_ids, mean), key=lambda t: -t[1])
    entry["ranked"] = [(c, class_labels[c], float(v)) for c, v in ranked]

    if ref is None:
        entry["verdict"] = "UNGUARDED"
        entry["ood"] = None
        return _withhold(entry, withheld)

    scores, _ = ood_scores(embeds, ref)
    median = float(np.median(scores))
    # Two bands, and the gap between them is the honest part. REFUSE at
    # Phase 9's 1.4, which was calibrated against a wildly different rig
    # and only catches photos that far out. WARN above the training set's
    # own 95th percentile, because measurement on this repo's held-out rig
    # showed the interesting failure sits *between* the two: sony_cam
    # photos score ~1.24 against training's ~0.99 while top-1 accuracy
    # halves, yet only 6% cross 1.4. A score in the warn band means the
    # model is working outside what it saw, and its answer is worth less
    # than the probability next to it suggests.
    warn_at = (ref.get("photo_scores") or {}).get("p95")
    entry["ood"] = {"median": sig12(median),
                    "frac_patches_over_threshold": round(float((scores > OOD_THRESHOLD).mean()), 3),
                    "threshold": OOD_THRESHOLD, "warn_above": warn_at}

    # Both metrics are recorded on every photo, whichever one decides. The probe
    # costs one dot product over embeddings that already exist, and keeping the
    # centroid median in the entry means the production log stays comparable
    # across the metric change -- otherwise the switch-over date becomes a
    # discontinuity in the only long-run record of what real photos score, and
    # the next calibration loses its own history.
    if ood_method not in ("auto", "centroid", "linear_probe"):
        raise ValueError(f"unknown ood_method {ood_method!r}")
    if ood_method == "linear_probe" and probe is None:
        raise ValueError("ood_method='linear_probe' but no probe is loaded for this checkpoint")
    if probe is not None:
        entry["ood"]["probe"] = sig12(probe_score(embeds, probe))

    if probe is not None and ood_method in ("auto", "linear_probe"):
        method, score = "linear_probe", entry["ood"]["probe"]
        threshold = PROBE_THRESHOLD
        # Warn band = the 20% conformal threshold of a probe fitted under ADR 0005, while one ships.
        # A probe fitted under ADR 0016 carries no conformal thresholds, so it has no band.
        w20 = (probe.get("thresholds_by_alpha") or {}).get("0.20")
        warn_at = float(w20) if w20 is not None and float(w20) < threshold else None
        warn_note = (
            f"This photo is less bean-like than most genuine photos (probe {score:.3f}, refusing "
            f"above {threshold:.3f}). Not refused, but treat the answer below as less reliable.")
        refuse_note = (
            "This does not look like a photo of coffee beans. Not offering a best guess: a ranked "
            "list over bean origins would be false precision for a photo that may contain no beans.")
    else:
        method, score, threshold = "centroid", sig12(median), OOD_THRESHOLD
        warn_note = (
            f"Above the training distribution's 95th percentile ({warn_at:.2f}). Not refused, but "
            f"treat the answer below as unreliable -- on this repo's held-out rig, photos in this "
            f"band lost about half their top-1 accuracy while staying under the refusal threshold."
        ) if warn_at else ""
        refuse_note = (
            "This photo does not resemble the training distribution. Not offering a best guess: on "
            "such photos the embedding sits roughly equidistant from every class, so a ranked list "
            "would be false precision.")
    entry["ood"].update({"method": method, "score": score, "threshold": threshold,
                         "warn_above": warn_at})

    # Message text lives here, once, rather than in the CLI printer or the web
    # response separately -- both callers show the exact same words for the exact
    # same verdict.
    if warn_at and threshold >= score > warn_at:
        entry["ood"]["warned"] = True
        entry["ood"]["note"] = warn_note
    if score > threshold:
        entry["verdict"] = "REFUSED (out of distribution)"
        entry["ood"]["note"] = refuse_note
        return entry
    entry["verdict"] = "predicted"
    return _withhold(entry, withheld)


def _withhold(entry: dict, withheld: frozenset[str]) -> dict:
    """ML-43 D13 on an answered entry: no answer if its top class is withheld, else the withheld ones left out."""
    if not withheld:
        return entry
    if entry["ranked"][0][0] in withheld:
        return {**entry, "verdict": NO_ANSWER}
    kept = [r for r in entry["ranked"] if r[0] not in withheld]
    total = sum(p for _, _, p in kept)
    return {**entry, "ranked": [(c, label, p / total) for c, label, p in kept]}


def warm_up(photo: Path, cfg: RunConfig, class_ids: list[str], class_labels: dict[str, str], classifier,
            ref: dict | None, probe: dict | None, segmenter, n_patches: int = 40,
            withheld: frozenset[str] = frozenset()) -> dict:
    """The web service's /analyze path on `photo`, once, before its first request (ADR 0021): every graph set up at
    its served batch and precision. `classify_one` is that whole path: /analyze runs its two steps, and the preview
    between them reads the segmentation the first step already made, so no graph runs outside it (ticket OPS-7
    P1). An error, or a non-finite answer, raises SystemExit, so it fails the worker's boot rather than a visitor's
    request. Returns what the boot log records."""
    t0 = time.monotonic()
    if not photo.is_file():
        raise SystemExit(f"warm-up photo {photo} is missing (ADR 0021)")
    entry = classify_one(photo, cfg, class_ids, class_labels, classifier, ref, n_patches=n_patches, tta=False,
                         probe=probe, segmenter=segmenter, withheld=withheld)
    if "ranked" not in entry:
        raise SystemExit(f"warm-up on {photo.name} gave no answer: {entry.get('verdict')} {entry.get('error', '')}")
    scores = [p for _, _, p in entry["ranked"]] + [v for v in (entry.get("ood") or {}).values()
                                                  if isinstance(v, float)]
    if not all(np.isfinite(scores)):
        raise SystemExit(f"warm-up on {photo.name} gave a non-finite answer: {entry['ranked']} {entry.get('ood')}")
    return {"photo": photo.name, "warm_up_s": round(time.monotonic() - t0, 2), "verdict": entry["verdict"]}


def _print_cli_verdict(name: str, entry: dict, ref: dict | None) -> None:
    """Reproduces exactly the per-photo stdout of the pre-refactor inline loop."""
    if entry["verdict"] == "REFUSED (unmeasurable)":
        print(f"\n{name}\n  -> REFUSED: cannot measure bean scale ({entry['error']})")
        return

    print(f"\n{name}")
    crop = entry.get("crop")
    if crop and crop.get("needs_review"):
        print(f"  crop: WARNING: {crop['note']}")
    if entry.get("seg_fallback"):
        print(f"  segment: mask covers {entry['mask_area_frac']:.1%} of the photo, under the tiny-mask "
              f"threshold -- whole photo used (D18)")
    print(f"  scale: frame spans {entry['beans_across']:.1f} beans (measured, not enforced)")

    if entry["verdict"] == "REFUSED (scale)":
        print("  -> REFUSED: photo is outside the trained patch scale, not predicting.")
        return

    ood = entry.get("ood")
    if ood is not None:
        # Print whichever metric actually decided, never a score from one paired
        # with a threshold from the other -- they live on different scales, and
        # the resulting "over by" would be arithmetic between unrelated numbers.
        score, thr = ood.get("score", ood["median"]), ood["threshold"]
        margin = score - thr
        if ood.get("method") == "linear_probe":
            print(f"  OOD: probe {score:.3f} vs threshold {thr:.3f} "
                  f"({'over' if margin > 0 else 'under'} by {abs(margin):.3f})"
                  f"   [centroid median {ood['median']:.2f}, not deciding]")
        else:
            print(f"  OOD: median distance {score:.2f} vs threshold {thr} "
                  f"({'over' if margin > 0 else 'under'} by {abs(margin):.2f})")
        # `note` is set by classify_one() -- same string the web response uses, so
        # the two callers can't drift on what this actually says.
        if ood.get("warned"):
            print(f"       WARNING: {ood['note']}")
        if entry["verdict"] == "REFUSED (out of distribution)":
            print(f"  -> REFUSED: {ood['note']}")
            return

    cid, label, pr = entry["ranked"][0]
    if entry["verdict"] == NO_ANSWER:
        # The web app's "No certain answer" (ML-43 D13); the CLI names the withheld class it would have given.
        print(f"  -> NO ANSWER: no certain answer (top class {cid} {label} p={pr:.3f} is withheld)")
        return
    print(f"  -> {cid} {label}  p={pr:.3f}" + ("" if ref else "   (unguarded)"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None,
                   help="a run's archived config.json; defaults to params.yaml. The checkpoint and the "
                        "patch geometry have to come from the same run or the parity this file exists "
                        "to preserve is broken at the first step.")
    p.add_argument("--ood-reference", default=None,
                   help="defaults to <checkpoint>.ood_reference.json, so the guard travels with the model")
    p.add_argument("--ood-probe", default=None,
                   help="defaults to <checkpoint>.ood_probe.json when it exists; fit one with "
                        "`python -m coffeecv.fit_ood_probe --checkpoint <checkpoint>`")
    p.add_argument("--ood-method", default="auto", choices=("auto", "centroid", "linear_probe"),
                   help="'auto' uses the probe when one sits beside the checkpoint and the Phase 10 "
                        "centroid metric otherwise. 'centroid' forces the pre-probe behaviour even "
                        "where a probe exists, which is how to reproduce an older verdict.")
    p.add_argument("--n-patches", type=int, default=40)
    p.add_argument("--no-tta", action="store_true",
                   help="disable dihedral test-time augmentation. The default is the checkpoint card's "
                        "inference_defaults.tta, off for a frozen ViT (it costs 8x and is unmeasured; the "
                        "retired ResNet18 cards turned it on).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg, cfg_source = config_for_checkpoint(Path(args.checkpoint), args.config)
    print(f"config: {cfg_source}")

    if not cfg.patch_beans_max:
        raise SystemExit(
            "This checkpoint's config has bean-unit patch sizing disabled (patch_beans_max=0), so there "
            "is no way to size patches from the photo alone -- the other sizing modes need to be told how "
            "the rig was framed. Inference is only defined for bean-unit runs."
        )

    classes = load_classes(REPO_ROOT / cfg.classes_file)
    class_ids, class_labels = list(classes.keys), dict(classes.labels)
    classifier = TorchClassifier(*load_model(Path(args.checkpoint), cfg.model_name, len(class_ids)))
    tta = False if args.no_tta else inference_tta_for(Path(args.checkpoint), cfg.model_name)
    withheld = withheld_classes_for(Path(args.checkpoint), class_ids)
    if withheld:
        print(f"withheld classes (never answered, ML-43 D13): {sorted(withheld)}")

    ref_path = Path(args.ood_reference) if args.ood_reference else reference_path_for(Path(args.checkpoint))
    ref = load_ood_reference(Path(args.checkpoint), classifier.embedding_dim, ref_path)
    if ref is None:
        print(f"OOD guard UNAVAILABLE: no reference at {ref_path}. Build one with "
              f"`python -m coffeecv.build_ood_reference --checkpoint {args.checkpoint}`. Predictions below are unguarded.")

    probe = None
    if args.ood_method != "centroid":
        probe = load_ood_probe(Path(args.checkpoint),
                               Path(args.ood_probe) if args.ood_probe else None, classifier.embedding_dim)
    if probe is not None:
        print(f"OOD guard: linear_probe from {probe['_path']} "
              f"(refusing above a fixed {PROBE_THRESHOLD}, ADR 0016)")
    elif ref is not None:
        print(f"OOD guard: centroid, threshold {OOD_THRESHOLD}")

    images = sorted(q for q in Path(args.images_dir).iterdir()
                    if q.suffix.lower() in {".jpg", ".jpeg", ".png"}
                    and not q.name.endswith(("__mask.png", "__beanmask.png")))
    if not images:
        raise FileNotFoundError(f"No images in {args.images_dir}")

    results = {}
    for idx, path in enumerate(images):
        # A user photo can be anything -- too small for the estimator's analysis
        # window, unreadable, not really beans. That is a refusal for this photo,
        # not a reason to abandon the batch, and it must not surface as a stack
        # trace to someone holding a phone.
        entry = classify_one(path, cfg, class_ids, class_labels, classifier, ref,
                              n_patches=args.n_patches, seed_key=[args.seed, idx], tta=tta,
                              probe=probe, ood_method=args.ood_method, withheld=withheld)
        results[path.name] = entry
        _print_cli_verdict(path.name, entry, ref)

    n_ref = sum(1 for r in results.values() if r["verdict"].startswith("REFUSED"))
    n_none = sum(1 for r in results.values() if r["verdict"] == NO_ANSWER)
    print(f"\n{len(results) - n_ref - n_none}/{len(results)} photos predicted, {n_ref} refused"
          + (f", {n_none} given no answer (withheld class)." if withheld else "."))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "checkpoint": str(args.checkpoint),
            "patch_beans": [cfg.patch_beans_min, cfg.patch_beans_max],
            "patch_store_size": cfg.patch_store_size,
            "patch_resize": cfg.patch_resize,
            "n_patches_per_image": args.n_patches,
            "tta": tta,
            "ood_reference": str(ref_path) if ref else None,
            "withheld_classes": sorted(withheld),
            "per_image": results,
        }, indent=2))
        print(f"Wrote {out}")


def _sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


if __name__ == "__main__":
    main()
