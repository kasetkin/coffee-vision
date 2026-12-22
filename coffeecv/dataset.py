"""Photo loading and the patch-based PyTorch Dataset for the coffee classes (`coffeecv.class_list`)."""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import torchvision.transforms.functional as TF

from coffeecv.bean_scale import estimate_bean_pitch
from coffeecv.class_list import ClassList
# load_rgb_image and RAW_EXTENSIONS moved to coffeecv.photo_io (ticket ML-7 P8: the web service decodes photos
# without importing torch); imported here for the callers that read them from this module.
from coffeecv import crop_io
from coffeecv.photo_io import DATASET_MAX_PIXELS, RAW_EXTENSIONS, load_rgb_image  # noqa: F401
from coffeecv.geometry import (
    Region,
    assert_jitter_fits,
    compute_valid_region_rect,
    sample_bean_unit_patch_boxes,
    sample_masked_bean_unit_boxes,
    sample_patch_boxes,
    sample_rotated_patch_boxes,
    sample_scaled_patch_boxes,
)

# The dataset's pixel limit (coffeecv.photo_io DATASET_MAX_PIXELS): a process that imports this module warns only
# above 268 MP and refuses above 537 MP. The web service never imports it (webapp/deploy/release_manifest.py
# LIBRARY): an upload keeps Pillow's default (tests/test_large_photos.py).
Image.MAX_IMAGE_PIXELS = DATASET_MAX_PIXELS

CLASS_DIR_RE = re.compile(r"^class_(\d+)__")
# "all" is every photo of the dirs passed (build_capture_dataset, the DINOv3
# fixture); it gets its own stream component so its boxes don't coincide with
# the test split's.
SPLIT_SEED_COMPONENT = {"train": 0, "val": 1, "test": 2, "all": 3}
# Photos a dataset loads at once (ticket ML-46). Threads: decoding the crop is ~90% of a photo's 1.8 s and leaves the
# GIL free (bighome, 16 photos: 28.2 s one by one, 7.7 s on 4 threads, 5.6 s on 8). Each holds one decoded photo.
PHOTO_THREADS = min(8, os.cpu_count() or 1)


# ---- Multi-photo capture-dir dataset (2026-08-07__box_pictures_all_classes and later) ----


def discover_classes_multi(cropped_dir: Path) -> list[str]:
    ids = set()
    for p in Path(cropped_dir).iterdir():
        if p.is_dir():
            m = CLASS_DIR_RE.match(p.name)
            if m:
                ids.add(m.group(1))
    if not ids:
        raise FileNotFoundError(f"No 'class_NNN__Label' directories found under {cropped_dir}")
    return sorted(ids)


def find_class_dir(cropped_dir: Path, class_id: str) -> Path:
    matches = [p for p in Path(cropped_dir).iterdir() if p.is_dir() and p.name.startswith(f"class_{class_id}__")]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one directory for class={class_id}, found {len(matches)}")
    return matches[0]


def bean_mask_path(cropped_photo: Path) -> Path:
    """The bean-region mask the segcrop stage writes beside a `*__cropped.jxl` (ticket ML-2; ML-19 D32): same stem,
    `__beanmask.png`, aligned pixel for pixel with the crop. Absent on a D18 fallback photo."""
    return crop_io.mask_path(cropped_photo)


def load_bean_mask(cropped_photo: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """The bool mask beside a segmenter crop, or None if there is none (a D18 fallback photo). A mask
    whose shape is not the crop's is refused: it would place patches against the wrong pixels."""
    path = bean_mask_path(cropped_photo)
    if not path.exists():
        return None
    mask = np.array(Image.open(path).convert("1"), dtype=bool)
    if mask.shape != tuple(shape):
        raise ValueError(f"{path.name} is {mask.shape}, its crop {tuple(shape)}")
    return mask


def list_cropped_photos(class_dir: Path) -> list[Path]:
    """`class_dir` lives under a crop root (`data/segcropped/<session or pool>/`), not
    the raw session directory — the crops are a pipeline output produced by the
    `segcrop` stage, while the raw photos stay `dvc add`-tracked data. Sibling files
    such as `segcrop_report.json` and the bean masks are excluded by the `*__cropped.jxl` glob (lossless crops of
    canonical photos since ticket ML-19 D32; `*__cropped.jpg`, JPEG q95 of the originals, before)."""
    photos = sorted(class_dir.glob(f"*{crop_io.CROP_SUFFIX}"))
    if not photos:
        raise FileNotFoundError(
            f"No cropped photos found in {class_dir}. Run the segmenter's crop stage first: "
            f"`dvc repro segcrop` (on the VM, at 4 threads)."
        )
    return photos


@dataclass(frozen=True)
class PatchMeta:
    """Where one extracted patch came from."""
    class_id: str  # the class key the patch is labelled with (ClassList.keys): a country since ML-3
    capture: str  # the capture dir's name (Capture.name)
    photo_name: str
    box: Region
    angle: float
    side: int  # patch side in *source* pixels before storage resize; varies under scale aug
    folder_id: str  # the class folder (coffee) the photo came from; equals class_id for per-folder classes


# The capture dirs a run trains on: one pool, data/segcropped/pool, merged by dvc.yaml's merge_segpool
# stage from every session's segcrop@<session> crops (ticket ML-8 D2, ADR 0024: no camera or rig anywhere
# in the data or training pipeline). fit_frozen_head.py trains on exactly this list,
# and params.yaml rests at it. Until ML-8 it named four pools, data/segcropped/cam_{pixel,sony,oneplus,
# iphone}, one per camera, merged by merge_segcam_* stages, and a dir's position here seeded its patch
# boxes; a model trained on them is rebuilt at its own commit. Until ticket ML-3 P2b this named the tray
# heuristic's data/cropped/cam_* pools.
CAPTURES = [
    "data/segcropped/pool",
]


def bean_share_rule(cfg) -> tuple[float, int] | None:
    """(patch_min_bean_share, patch_max_attempts_factor) for a run on the segmenter's pools, where
    MultiPhotoPatchDataset places patches by the D17 rule against each photo's mask; None on the tray
    heuristic's pools, whose crops are all-bean rectangles with no mask."""
    if cfg.crop_method == "segment":
        return cfg.patch_min_bean_share, cfg.patch_max_attempts_factor
    if cfg.crop_method != "tray_heuristic":
        raise ValueError(f"unknown crop_method {cfg.crop_method!r}")
    return None


@dataclass(frozen=True)
class Capture:
    """One capture dir under data/segcropped/: a name and where its crops live.

    Since ticket ML-8 (D2, ADR 0024) training reads one, the pool of every session's crops. It is not a
    label, not a unit of evaluation, of the patch budget or of the box seed: photos are pooled across every
    capture dir passed and split per class (`split_photos_by_class`), and the budget is per class over the
    pooled photos. A capture survives as the first half of the split's sort key and as provenance in
    PatchMeta. Until ML-8 the four camera pools were the budget's unit and a dir's position seeded its boxes.
    """
    name: str
    cropped_dir: Path


def resolve_captures(cropped_dirs: list[Path]) -> list[Capture]:
    """`.../data/segcropped/<name>` -> Capture(name=<name>)."""
    captures = []
    for path in cropped_dirs:
        if not path.is_dir():
            raise FileNotFoundError(
                f"No cropped capture dir at {path}. Run the segmenter's crop stages first: "
                f"`dvc repro -s merge_segpool` (after the segcrop@<session> stages)."
            )
        captures.append(Capture(name=path.name, cropped_dir=path))
    if not captures:
        raise ValueError("At least one capture dir is required")
    # The name is the capture half of the pooled split's sort key (CapturePhoto),
    # so two dirs sharing a basename would make that key ambiguous.
    names = [c.name for c in captures]
    if len(set(names)) != len(names):
        raise ValueError(f"capture dir names must be unique, got {names}")
    return captures


@dataclass(frozen=True, order=True)
class CapturePhoto:
    """One cropped photo in its class's pool, tagged with the capture dir it came from.

    Ordered (and compared, and hashed) by `(capture, name)` only: that is the global
    key the pooled split sorts on before it shuffles, so which split a photo lands in
    depends on the seed, the class and the set of photos -- never on the order the
    capture dirs happen to be listed in config.
    """
    capture: str  # Capture.name, the capture dir's basename
    name: str     # photo file name
    path: Path = field(compare=False)
    folder_id: str | None = field(default=None, compare=False)  # its class folder (coffee)


def pooled_class_photos(captures: list[Capture], folder_ids) -> tuple[list[CapturePhoto], list[str]]:
    """(every cropped photo of one class -- all of `folder_ids`, its class folders -- across `captures`,
    sorted by the global key; the names of the captures with none of those folders at all).

    A class pools several folders since ML-3 (a country's coffees, `ClassList.folders`). Within one
    capture they share one pool and one patch budget (D6). The split key stays (capture, photo name), so
    a name repeated across the folders makes `split_photos_by_class` refuse the pool.

    A dir lacking a class is tolerated (a single-session dir rarely has every class). A class
    directory that exists but holds no crops is not, and still raises from
    `list_cropped_photos` -- that means the crop stage has not run.
    """
    if isinstance(folder_ids, str):
        raise TypeError("pooled_class_photos takes a class's folder ids (ClassList.folders[key]), not one id")
    pool: list[CapturePhoto] = []
    absent: list[str] = []
    for capture in captures:
        found = False
        for folder_id in folder_ids:
            try:
                class_dir = find_class_dir(capture.cropped_dir, folder_id)
            except FileNotFoundError:
                continue
            found = True
            pool.extend(CapturePhoto(capture.name, p.name, p, folder_id) for p in list_cropped_photos(class_dir))
        if not found:
            absent.append(capture.name)
    return sorted(pool), absent


def split_photos_by_class(
    photos: list[CapturePhoto], seed: int, class_idx: int, photo_frac: dict[str, float],
) -> dict[str, list[CapturePhoto]]:
    """Split one class's photos, pooled across every capture dir, into train/val/test.

    Pooled (ticket ML-1, D1(b), 2026-09-29): the split is computed once per class
    over the union of all capture dirs' photos, not once per (capture dir, class) as
    before. Since ticket ML-8 training passes one dir, the pool of every session.

    Order-independent by construction: the pool is sorted by the global
    `(capture, name)` key *before* the seeded shuffle, and the shuffle is seeded on
    `(seed, class_idx)` alone. Reordering `train_capture_dirs` therefore cannot move a
    photo between splits. Each split is returned sorted by the same key, so any
    per-dir subset a caller filters out of it is in a stable order too.

    Shuffles (not just slices in filename order) before splitting, since filenames
    encode capture timestamp and photos within one class's shoot could still carry a
    time-correlated drift -- see the lighting-drift finding that broke the original
    per-image crop heuristic. Shuffling avoids a train/val/test split that quietly
    correlates with capture order.

    Fractional, not a fixed count: val and test are each a fraction of however many
    photos the pool holds, floored at 1 so every class gets real val/test coverage;
    train gets the remainder.
    """
    pool = sorted(photos)
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate (capture, photo name) in the pool -- the split key would be ambiguous")
    n = len(pool)
    n_val = max(1, round(photo_frac["val"] * n))
    n_test = max(1, round(photo_frac["test"] * n))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(
            f"{n} photos is too few to split at fractions {photo_frac} "
            f"(train would be {n_train}); need at least 3 photos of a class across all capture dirs"
        )
    # 9999 keeps this stream distinct from patch-box sampling (_extract_photo).
    rng = np.random.default_rng([seed, class_idx, 9999])
    shuffled = [pool[i] for i in rng.permutation(n)]
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def split_census(captures: list[Capture], classes: ClassList, seed: int,
                 photo_frac: dict[str, float]) -> dict[str, dict]:
    """Photo counts of the pooled split, per class, per split, per capture dir -- no
    image is decoded, so this is cheap enough to run anywhere.

    `{class key: {"pooled": n, "absent": [dirs without the class],
                 "train"|"val"|"test": {capture: n_photos, ...}}}`, with every dir that
    has the class present in each split's dict, zero included. With one pool (ticket ML-8)
    a zero is a class with no photo in that split. `coffeecv.split_report` prints this.
    """
    census: dict[str, dict] = {}
    for class_idx, key in enumerate(classes.keys):
        pool, absent = pooled_class_photos(captures, classes.folders[key])
        entry: dict = {"pooled": len(pool), "absent": absent}
        have = [c.name for c in captures if c.name not in absent]
        if pool:
            for split, chosen in split_photos_by_class(pool, seed, class_idx, photo_frac).items():
                entry[split] = {name: sum(1 for p in chosen if p.capture == name) for name in have}
        census[key] = entry
    return census


@dataclass
class PhotoPatches:
    """What MultiPhotoPatchDataset._extract_photo found in one photo."""
    name: str
    patches: list[np.ndarray] = field(default_factory=list)
    meta: list[PatchMeta] = field(default_factory=list)
    pitch: float | None = None     # the bean pitch, for bean-unit patches only
    n_clamped: int = 0
    n_below_share: int = 0
    fallback: bool = False         # no bean mask beside the crop (D18)


class MultiPhotoPatchDataset(Dataset):
    """Patch dataset over one or more capture dirs (since ticket ML-8, training passes one: the pool).

    Each class has many already-"cropped" photos per dir (one subfolder per
    class; for frame-filling dirs the crop stage is a byte-copy passthrough).
    Train/val/test are split at the *photo* level -- disjoint photos per split --
    rather than by spatial region of one photo, so a split never shares a single
    photo's lighting/colour with another split. The photo split is pooled across
    every dir per class (`split_photos_by_class`, ticket ML-1 D1(b)), and the patch
    budget is per class, spread over the class's photos in the split (ticket ML-8 D8;
    until then per (dir, class)).

    Patches are materialised at construction rather than held as whole photos.
    That is forced by photo size: the 2026-08-09 sessions decode to 37 MB and 57 MB
    per photo, so the previous "keep every photo in RAM" approach needed 5.5 GB to
    train on two of them and 10.4 GB to evaluate on sony_cam, against ~8 GB
    available. Extracting each photo's patches and then dropping the photo caps
    peak memory at PHOTO_THREADS photos plus the patch store. This changes no semantics:
    patch boxes were always fixed at construction, so nothing that varies per
    epoch is being frozen here -- only the photometric transforms vary per epoch,
    and those still run in __getitem__.

    `patch_store_size` is the edge length patches are kept at. None means "keep
    the full crop_size", which is what a single-dir run should use to stay
    comparable with pre-Phase-11 experiments; multi-dir runs set it to bound
    memory. It must stay comfortably above `resize` so downstream zoom
    augmentation crops into real detail instead of upsampling.
    """

    def __init__(
        self,
        captures: list[Capture],
        classes: ClassList,
        split: str,
        seed: int,
        crop_size: int,
        resize: int,
        safety_margin: float,
        patches_per_class: dict[str, int],
        photo_frac: dict[str, float],
        transform=None,
        rotation_jitter_degrees: float = 0.0,
        patch_store_size: int | None = None,
        patch_scale_frac: tuple[float, float] | None = None,
        patch_beans: tuple[float, float] | None = None,
        pitch_geometry: dict | None = None,
        bean_share_rule: tuple[float, int] | None = None,
    ):
        assert split in ("train", "val", "test", "all")
        self.split = split
        self.captures = captures
        self.classes = classes
        self.class_ids = list(classes.keys)
        self.resize = resize
        self.crop_size = crop_size
        self.transform = transform
        self.patch_store_size = patch_store_size
        # Bean-pitch estimator geometry, from RunConfig via bean_scale.pitch_kwargs.
        # Empty dict = the module defaults, i.e. every run before 2026-09-03.
        self.pitch_geometry = pitch_geometry or {}
        # Scale augmentation applies to *every* split, not just train. That is
        # the opposite of the usual rule, and deliberate: the patch side is what
        # decides how many beans a patch covers, so evaluating at one fixed pixel
        # size would score each capture at a different bean coverage, and a val
        # or test number would partly measure magnification rather than the
        # model. Eval draws are seeded, so they stay deterministic.
        # Bean-unit sizing takes precedence: it is the only mode that is
        # measurable at inference, since it needs no knowledge of how the photo
        # was framed. See coffeecv/bean_scale.py.
        self.patch_beans = patch_beans
        self.n_clamped = 0
        self.pitch_by_photo: dict[str, float] = {}
        self.patch_scale_frac = patch_scale_frac
        # Ticket ML-2 D17/D18 (`bean_share_rule(cfg)`): on the segmenter's pools each photo's patches are
        # placed against its `__beanmask.png`, exactly as infer.patches_for_photo places them against the
        # mask it computes live. A photo with no mask is a D18 fallback and accepts every box.
        self.bean_share_rule = bean_share_rule
        self.n_below_share = 0
        self.fallback_photos: list[str] = []
        if bean_share_rule is not None and patch_beans is None:
            raise ValueError("bean_share_rule (crop_method 'segment') needs bean-unit patch sizing (patch_beans)")
        if patch_beans is not None and patch_store_size is None:
            raise ValueError("patch_beans requires patch_store_size to be set")
        if patch_scale_frac is not None and patch_store_size is None:
            # Sides then vary from ~170px to ~2275px across captures; storing them at
            # native size would make memory depend on the draw (a single 2275px
            # patch is 15 MB).
            raise ValueError("patch_scale_frac requires patch_store_size to be set")
        # Train-only, like every other augmentation: val/test stay deterministic.
        self.rotation_jitter_degrees = rotation_jitter_degrees if split == "train" else 0.0

        self.class_labels = dict(classes.labels)

        # Budget is per class (ticket ML-8 D8: 600/160/160), spread evenly over the class's
        # photos in this split, whichever dir each came from. Until ML-8 it was per class
        # *per capture dir*, so a class missing from one of the four camera pools got
        # three quarters of the others' patches.
        n_patches_total = patches_per_class[split]
        self._patches: list[np.ndarray] = []
        # Provenance per patch. The photo itself is dropped after extraction, so
        # this is the only remaining record of where a patch came from -- the
        # predictions CSVs carry it, and it is worth having when a patch looks wrong.
        self._meta: list[PatchMeta] = []
        # (dir, class_id) pairs where the dir has no directory for the class at all.
        # Tolerated: other dirs may still supply the class.
        self.absent: list[tuple[str, str]] = []
        # Classes with no photos in ANY dir passed. A total loss for train/val/test
        # (raised below); tolerated for split="all", where one dir is scored as it is.
        self.missing_classes: list[str] = []
        todo: list[tuple] = []     # _extract_photo's arguments, in patch order

        for class_idx, class_id in enumerate(self.class_ids):
            pool, absent = pooled_class_photos(captures, classes.folders[class_id])
            for name in absent:
                self.absent.append((name, class_id))
                print(f"  WARNING: {name} has no class {class_id} -- it contributes nothing to "
                      f"that class ({split} split)")
            if not pool:
                self.missing_classes.append(class_id)
                continue
            if split == "all":
                # Every photo of every dir passed; nothing is withheld.
                selected = pool
            else:
                selected = split_photos_by_class(pool, seed, class_idx, photo_frac)[split]

            # `selected` is sorted by the (capture, name) key: photo_idx below is the
            # photo's rank among the class's photos in the split, and _extract_photo's
            # box RNG is keyed on it.
            base, extra = divmod(n_patches_total, len(selected))
            for photo_idx, photo in enumerate(selected):
                n_patches = base + (1 if photo_idx < extra else 0)
                todo.append((photo.path, n_patches, seed, class_idx, photo_idx,
                             class_id, photo.folder_id, photo.capture, crop_size, safety_margin))

        # For train/val/test a class absent from EVERY dir really is a total loss
        # (the model would never see it), which is different from "absent from some
        # of several dirs" -- that is `absent` above, and fine.
        if split != "all" and self.missing_classes:
            raise ValueError(
                f"class(es) {self.missing_classes} not found in ANY of the capture dirs passed to "
                f"this dataset ({[c.name for c in captures]}) -- every class must exist in at least one "
                f"dir, or the model can never see it at all. A class missing from SOME but not all "
                f"dirs is fine (see `absent`); this is a total loss."
            )

        # Indices into class_ids that this dataset actually has data for -- lets
        # the metrics layer exclude a never-present class from a macro average
        # instead of scoring it as a phantom F1=0 (see compute_split_metrics's
        # macro_labels). Equal to every index for train/val/test.
        self.present_class_idxs = [
            i for i, c in enumerate(self.class_ids) if c not in self.missing_classes
        ]

        # Every photo draws from its own generator, and the results are taken in `todo`'s order, so the patches are
        # those of a one-by-one loop whatever the thread count (tests/test_pooled_split.py).
        workers = ThreadPoolExecutor(PHOTO_THREADS, thread_name_prefix="photo")
        try:
            for found in workers.map(lambda args: self._extract_photo(*args), todo):
                self._patches += found.patches
                self._meta += found.meta
                self.n_clamped += found.n_clamped
                self.n_below_share += found.n_below_share
                if found.pitch is not None:
                    self.pitch_by_photo[found.name] = found.pitch
                if found.fallback:
                    self.fallback_photos.append(found.name)
        finally:
            workers.shutdown(cancel_futures=True)     # after a photo that fails, the queued ones are dropped

    def _extract_photo(
        self, photo_path: Path, n_patches: int, seed: int, class_idx: int,
        photo_idx: int, class_id: str, folder_id: str, capture_name: str, crop_size: int,
        safety_margin: float,
    ) -> PhotoPatches:
        """Load one photo, cut its patches out, and let the photo go. Runs on several threads at once, so it
        changes nothing on `self`: what it found is returned.

        The box RNG key is `[seed, class_idx, photo_idx, split]` since ticket ML-8 (D2): until then
        it also held the capture dir's position in the list (`capture_idx`, formerly `rig_idx`)."""
        out = PhotoPatches(photo_path.name)
        rgb = crop_io.load_crop(photo_path)
        h, w = rgb.shape[:2]
        region = compute_valid_region_rect(h, w, safety_margin)
        rng = np.random.default_rng(
            [seed, class_idx, photo_idx, SPLIT_SEED_COMPONENT[self.split]]
        )
        if self.patch_beans is not None:
            # Estimated per photo, never per session: at inference there is only
            # one photo, so a session-level estimate here would train the model
            # on a precision it will not have in the field.
            gray = (rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114)
            pitch = estimate_bean_pitch(gray.astype(np.uint8), **self.pitch_geometry)
            out.pitch = pitch
            if self.bean_share_rule is not None:
                mask = load_bean_mask(photo_path, rgb.shape[:2])
                out.fallback = mask is None
                boxes, clamped, below = sample_masked_bean_unit_boxes(
                    rng, region, n_patches, pitch, self.patch_beans[0], self.patch_beans[1],
                    mask, *self.bean_share_rule, self.rotation_jitter_degrees,
                )
                out.n_below_share = below
            else:
                boxes, clamped = sample_bean_unit_patch_boxes(
                    rng, region, n_patches, pitch, self.patch_beans[0], self.patch_beans[1],
                    self.rotation_jitter_degrees,
                )
            out.n_clamped = clamped
        elif self.patch_scale_frac is not None:
            frac_min, frac_max = self.patch_scale_frac
            boxes = sample_scaled_patch_boxes(
                rng, region, n_patches, frac_min, frac_max, self.rotation_jitter_degrees
            )
        elif self.rotation_jitter_degrees > 0:
            assert_jitter_fits(region, crop_size, self.rotation_jitter_degrees)
            boxes = [
                (box, angle, crop_size)
                for box, angle in sample_rotated_patch_boxes(
                    rng, region, n_patches, crop_size, self.rotation_jitter_degrees
                )
            ]
        else:
            boxes = [
                (box, 0.0, crop_size)
                for box in sample_patch_boxes(rng, region, n_patches, crop_size)
            ]

        for box, angle, side in boxes:
            patch = Image.fromarray(rgb[box.y0:box.y1, box.x0:box.x1])
            if angle:
                # `box` is the bounding box of the rotated crop, so rotating it
                # and centre-cropping back lands entirely on real pixels -- no fill.
                patch = TF.center_crop(
                    TF.rotate(patch, angle, interpolation=TF.InterpolationMode.BILINEAR),
                    [side, side],
                )
            if self.patch_store_size is not None and patch.size[0] != self.patch_store_size:
                patch = patch.resize(
                    (self.patch_store_size, self.patch_store_size), Image.BILINEAR
                )
            out.patches.append(np.asarray(patch, dtype=np.uint8))
            out.meta.append(PatchMeta(class_id, capture_name, photo_path.name, box, angle, side, folder_id))
        return out

    def __len__(self) -> int:
        return len(self._patches)

    @property
    def patches(self) -> list[np.ndarray]:
        """The stored patches, HxWx3 uint8 at patch_store_size, before any transform: what the frozen head's
        augmented views are drawn from (fit_frozen_head.embed_views). Read-only by convention."""
        return self._patches

    @property
    def meta(self) -> list[PatchMeta]:
        """Each stored patch's provenance (PatchMeta), in patch order. Read-only by convention."""
        return self._meta

    def capture_names(self) -> list[str]:
        """Per-sample capture dir name (provenance; no metric is broken down by it)."""
        return [m.capture for m in self._meta]

    def __getitem__(self, idx: int):
        pil_patch = Image.fromarray(self._patches[idx])
        label = self.classes.index(self._meta[idx].class_id)
        if self.transform is not None:
            tensor = self.transform(pil_patch)
        else:
            pil_patch = pil_patch.resize((self.resize, self.resize), Image.BILINEAR)
            tensor = torch.from_numpy(np.array(pil_patch)).permute(2, 0, 1).float() / 255.0
        return tensor, label
