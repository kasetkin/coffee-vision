"""Measure the shipped OOD guard on the segmenter dataset's test split (ADR 0016, ticket ML-5 D16).

The guard is the checkpoint's linear probe at the fixed `infer.PROBE_THRESHOLD`, run on every photo after
classification. This module scores every **test** photo of `labels/ml5/seg_dataset.yaml` through the serving
path (`patches_for_photo`, so the segmenter's crop or its whole-frame fallback, then `probe_score`) and
reports:

- negatives caught: probe score above the threshold, overall and per batch (ticket ML-8 D9: no scenario tags);
- positives refused (segmenter positives, pool photos, internet positives), per source and apart by whether
  the classifier trained on the photo: its train split holds a file with the same sha256. Segmenter
  positives are often byte copies of pool photos, so the bytes decide, not the path;
- beside the probe (D9, D22): the segmenter's empty-mask rate on the test negatives, and its empty-or-tiny
  rate (a mask under the checkpoint's seg_min_area_frac, the D18 fallback serving takes), overall and per batch.
  Not a guard: the probe refuses, these say how often the segmenter alone would have.

A photo `classify_one` cannot measure (no bean pitch) counts as caught or refused, because that is what the
user gets, and is counted apart. Training and validation photos are never scored here; `fit_ood_probe`
fits on the training and validation negatives, so the test split is the only unseen evidence. Nothing is
chosen from these numbers (the threshold is fixed), so running this again spends nothing.

The method comparison this file used to run (centroid, kNN, Mahalanobis, energy, ensembles; ADR 0005,
docs/ood_guard_eval.md) chose the probe and retired with the calibrated threshold; it is in git history.

    python -m coffeecv.ood_eval --checkpoint models/dino3b16_segxl0v3_country_aug8_s123.pt --out ood.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from coffeecv.canonical import DATASET, is_photo
from coffeecv.canonical_store import canonical_for
from coffeecv.class_list import ClassList, load_classes
from coffeecv.config import CHECKPOINTS_DIR, REPO_ROOT, RunConfig
from coffeecv.dataset import pooled_class_photos, resolve_captures, split_photos_by_class
from coffeecv.infer import (LEGACY_CONFIG_NOTE, PROBE_THRESHOLD, _sha, config_for_checkpoint,
                            embedding_dim_of, forward_with_embeddings, inference_tta_for, load_model, load_ood_probe,
                            patches_for_photo, probe_path_for, probe_score)
from coffeecv.repo_files import sha256_file
from coffeecv.seg_dataset import SEG_DATASET_FILE, SOURCES, load_seg_dataset
from coffeecv.transforms import build_eval_transform

class Measured(NamedTuple):
    """One photo through the serving path: the probe's score (None: unmeasurable, which classify_one refuses)
    and what the segmenter gave (None: not known, as on an unmeasurable photo or a checkpoint without one)."""
    score: float | None
    empty: bool | None = None               # the segmenter's mask is empty
    empty_or_tiny: bool | None = None       # empty or under seg_min_area_frac: serving's D18 fallback


def _counts(rows: list[dict], key: str) -> dict:
    return {"n": len(rows), key: sum(r["over"] for r in rows), "unmeasurable": sum(r["score"] is None for r in rows)}


def _seg_counts(rows: list[dict]) -> dict:
    return {"n": len(rows), "empty": sum(r["empty"] is True for r in rows),
            "empty_or_tiny": sum(r["empty_or_tiny"] is True for r in rows),
            "unknown": sum(r["empty_or_tiny"] is None for r in rows)}


def guard_report(photos: list[dict], measure: Callable[[str], Measured], trained_sha256: set[str],
                 threshold: float = PROBE_THRESHOLD, min_area_frac: float | None = None) -> dict:
    """Score the test split of `photos` (from `load_seg_dataset`) and count, at `threshold`, negatives
    caught and positives refused, and the segmenter's empty and empty-or-tiny masks on the negatives.
    `measure(path)` is one photo's `Measured`; an unmeasurable photo counts as over the threshold, as
    classify_one refuses it. `trained_sha256` holds the sha256 of every photo the classifier trained on.
    `min_area_frac` is the tiny-mask threshold behind `empty_or_tiny`, recorded for the printout."""
    rows = []
    for e in photos:
        if e["split"] != "test":
            continue
        m = measure(e["path"])
        rows.append({"path": e["path"], "source": e["source"], "batch": e.get("batch"), "score": m.score,
                     "over": m.score is None or m.score > threshold, "trained": e["sha256"] in trained_sha256,
                     "empty": m.empty, "empty_or_tiny": m.empty_or_tiny})
    neg = [r for r in rows if r["source"] == "negative"]
    batches = sorted({r["batch"] for r in neg})
    pos = [r for r in rows if r["source"] != "negative"]

    def by_training(group: list[dict]) -> dict:
        return {"trained": _counts([r for r in group if r["trained"]], "refused"),
                "not_trained": _counts([r for r in group if not r["trained"]], "refused")}

    return {
        "threshold": threshold,
        "min_area_frac": min_area_frac,
        "negatives": {"all": _counts(neg, "caught"),
                      "by_batch": {b: _counts([r for r in neg if r["batch"] == b], "caught") for b in batches},
                      "segmenter": {"all": _seg_counts(neg),
                                    "by_batch": {b: _seg_counts([r for r in neg if r["batch"] == b])
                                                 for b in batches}}},
        "positives": {**{s: by_training([r for r in pos if r["source"] == s])
                         for s in SOURCES if s != "negative"},
                      "all": by_training(pos)},
        "per_photo": rows,
    }


def format_report(report: dict) -> str:
    """The report as printed: counts with Wilson 95% intervals, unmeasurable photos named apart."""
    def line(label: str, c: dict, key: str) -> str:
        if not c["n"]:
            return f"  {label}: none"
        lo, hi = wilson(c[key], c["n"])
        un = f", {c['unmeasurable']} of them unmeasurable" if c["unmeasurable"] else ""
        return f"  {label}: {c[key]}/{c['n']} ({c[key] / c['n']:.0%}, 95% CI {lo:.0%}-{hi:.0%}{un})"

    thr = f"{report['threshold']:g}"
    neg = report["negatives"]
    out = [f"test split, probe threshold {thr} (fixed, ADR 0016)",
           line(f"negatives caught at {thr}", neg["all"], "caught").strip()]
    out += [line(f"  {batch}", c, "caught") for batch, c in neg["by_batch"].items()]
    tiny = f"area < {report['min_area_frac']:g}" if report.get("min_area_frac") is not None else "tiny"
    seg = neg["segmenter"]
    out.append("segmenter on the test negatives (beside the probe, not a guard; D9, D22):")
    for label, c in (("all", seg["all"]), *((f"  {b}", c) for b, c in seg["by_batch"].items())):
        un = f"; {c['unknown']} unknown (unmeasurable or no segmenter)" if c["unknown"] else ""
        out.append(f"  {label}: empty mask: {c['empty']}/{c['n']}, empty or tiny ({tiny}): "
                   f"{c['empty_or_tiny']}/{c['n']}{un}")
    out.append(f"positives refused at {thr}:")
    for source, c in report["positives"].items():
        out.append(line(f"{source}, trained on", c["trained"], "refused"))
        out.append(line(f"{source}, not trained on", c["not_trained"], "refused"))
    return "\n".join(out)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- correct near 0 and 1, where normal-approx isn't.

    Kept local: the photo-pooling evaluator it was once copied from was retired
    with the fold protocol (ticket ML-1).
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))



def raw_photo_index(dataset: Path = DATASET) -> dict[str, Path]:
    """Filename stem -> raw photo, across every session in `dataset/`: every original the store canonicalizes
    (`canonical.is_photo`), a DNG or a JPEG XL as much as a JPEG.

    An index rather than a path transform because the pool a checkpoint trains on
    is a *merged* one (`data/segcropped/pool` is every session stitched together by
    the merge_segpool stage; until ticket ML-8, four camera pools), so a cropped photo's
    directory no longer names the session its raw original lives in. The stems survive both the crop and the
    merge unchanged and are unique across the whole tree, which makes them the one
    thing that still joins the two sides. Two originals with one stem (a RAW beside its JPEG, two photos to the
    store) would make a crop ambiguous, so they are refused.
    """
    index: dict[str, Path] = {}
    for class_dir in dataset.glob("*/class_*__*"):
        for p in class_dir.iterdir():
            if p.is_file() and is_photo(p):
                if p.stem in index:
                    raise ValueError(f"two originals with the stem {p.stem!r}, {index[p.stem]} and {p}: "
                                     "a crop names its original by stem alone")
                index[p.stem] = p
    return index


def raw_photo_for(cropped: Path, index: dict[str, Path]) -> Path:
    stem = cropped.name.replace("__cropped.jxl", "").replace("__cropped.jpg", "")
    if stem not in index:
        raise FileNotFoundError(f"No raw photo under dataset/ for {cropped.name}")
    return index[stem]


def split_config(checkpoint: Path, explicit: str | None) -> tuple[RunConfig, str]:
    """`infer.config_for_checkpoint`, for a caller of `id_photos`: a checkpoint trained before ticket ML-1
    (its card or config says `train_rigs`) is refused, because the pooled split id_photos recomputes is not
    the per-camera split it trained on, so its "train" and "test" photos would be the wrong ones."""
    cfg, source = config_for_checkpoint(checkpoint, explicit)
    if LEGACY_CONFIG_NOTE in source:
        raise ValueError(f"{checkpoint} was trained before ticket ML-1 ({source}): id_photos cannot recompute "
                         "its photo split, so which photos it trained on is unknown here")
    return cfg, source


def id_photos(cfg, classes: ClassList, split: str) -> list[Path]:
    """The checkpoint's own `split` photos (train, val or test), as *raw* paths.

    Reuses the training pipeline's own pooled split (`pooled_class_photos` +
    `split_photos_by_class`) with this checkpoint's seed, so for a checkpoint trained
    by the current code the photos returned are the ones it actually held out.

    NOT for a checkpoint trained before ticket ML-1 (2026-09-29); `split_config`
    refuses one. Those were split per camera and class with a camera-position
    seed; the pooled split recomputed here is a different partition, so part of
    what it returns as "held out" was in that checkpoint's training set and scores
    optimistically in-distribution. Such a card still carries the legacy
    `train_rigs` key, which `infer.config_for_checkpoint` names in the config source
    it returns.

    There used to be a second list here, every photo of the checkpoint's held-out
    camera; with no camera held out since ML-1 there is none.

    Each class pools its folders at its own class index, as MultiPhotoPatchDataset does. A class with
    no photos in any pool raises (ticket ML-3): skipping it would drop that class from the probe's
    positives without a word.
    """
    train_dirs, _ = cfg.resolve_paths()
    frac = {"train": cfg.train_photo_frac, "val": cfg.val_photo_frac, "test": cfg.test_photo_frac}
    index = raw_photo_index()
    captures = resolve_captures(train_dirs)

    train_photos: list[Path] = []
    for class_idx, key in enumerate(classes.keys):
        pool, _absent = pooled_class_photos(captures, classes.folders[key])  # a dir need not carry every class
        if not pool:
            raise ValueError(f"class {key} (folders {', '.join(classes.folders[key])}) has no photos in "
                             f"{[c.name for c in captures]}")
        chosen = split_photos_by_class(pool, cfg.seed, class_idx, frac)[split]
        train_photos.extend(raw_photo_for(p.path, index) for p in chosen)

    return train_photos


class Unmeasurable(Exception):
    """Pitch estimation threw, so no patches exist to score.

    `classify_one` turns this into `REFUSED (unmeasurable)` -- a refusal, just not
    one the OOD metric produced. It has to stay distinguishable here: scoring it as
    a very high number would credit whichever metric is being tested for a refusal
    it had no part in, and dropping it silently would understate how often the
    pipeline declines to answer.
    """


def cache_key(cache_dir: Path, ckpt_sha: str, cfg: RunConfig, n_patches: int, tta: bool, path: Path) -> Path:
    """The cache file of one photo's forward pass: the checkpoint, the patch count, TTA, the photo, and a hash of
    the whole config, which names the segmenter, its threshold and the patch geometry (ML-40 P6 runs a checkpoint
    with another segmenter through --config; a hit across configs would be silent).

    The version leads the name because entries written before logits (v2) or the segmenter's empty-mask flag
    (v3, ML-5 D9) cannot serve a request that needs them; v4 (ML-19) entries are measured from canonical photos;
    v5 (ML-40) keys the config."""
    config = hashlib.sha256(json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()
    return cache_dir / f"v5_{ckpt_sha[:12]}_{n_patches}_{int(tta)}_{path.stem}_{config[:12]}.npz"


def embed_photo(path: Path, cfg, model, head, n_patches: int, tta: bool,
                 cache_dir: Path | None, ckpt_sha: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """(probs, embeds, diagnostics) for one photo, cached on disk.

    The cache is keyed by the checkpoint hash as well as the photo, because
    embeddings only mean anything relative to the weights that produced them --
    the same reason `infer.py` refuses a reference built for a different
    checkpoint. Caching matters here because scoring is ~5s/photo under TTA and
    every additional candidate metric re-reads the same forward passes.
    """
    # Since ticket ML-19 P6 a photo under dataset/ is measured from its canonical photo, as serving will see it
    # (coffeecv.canonical_store: a missing one is an error); coffeecv.photo_io.load_rgb_image reads it as sRGB.
    if any(a.name == "dataset" for a in Path(path).resolve().parents):
        path = canonical_for(path)
    key = None
    if cache_dir is not None:
        key = cache_key(cache_dir, ckpt_sha, cfg, n_patches, tta, path)
        if key.exists():
            z = np.load(key, allow_pickle=True)
            diag = json.loads(str(z["diag"]))
            if diag.get("unmeasurable"):
                raise Unmeasurable(diag["error"])
            return z["probs"], z["embeds"], z["logits"], diag

    try:
        patches, diag = patches_for_photo(path, cfg, n_patches, [42, 0])
    except (ValueError, OSError) as exc:
        # Same catch classify_one uses, so the harness declines on exactly the
        # photos production declines on rather than on its own set.
        if key is not None:
            key.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(key, probs=np.zeros(0), embeds=np.zeros(0),
                                diag=json.dumps({"unmeasurable": True, "error": str(exc)}))
        raise Unmeasurable(str(exc)) from exc
    transform = build_eval_transform(cfg.patch_resize)
    probs, embeds, logits = forward_with_embeddings(
        model, head, torch.stack([transform(x) for x in patches]), tta=tta, return_logits=True)

    if key is not None:
        key.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(key, probs=probs, embeds=embeds, logits=logits,
                            diag=json.dumps(diag))
    return probs, embeds, logits, diag


def _fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0,
                   iters: int = 400, lr: float = 0.5) -> np.ndarray:
    """Plain L2-regularised logistic regression, full-batch, standardised inputs.

    Hand-rolled because sklearn is not a dependency here. Full-batch gradient
    descent with a fixed step and fixed iteration count keeps it deterministic,
    which matters more than convergence speed for a few thousand rows.
    """
    x = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ (p - y) / len(x)
        grad[:-1] += l2 * w[:-1] / len(x)
        w -= lr * grad
    return w


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(CHECKPOINTS_DIR / "best.pt"))
    p.add_argument("--config", default=None,
                   help="defaults to the config archived beside the checkpoint; see infer.py")
    p.add_argument("--dataset", default=str(SEG_DATASET_FILE), help="the segmenter dataset file")
    p.add_argument("--probe", default=None, help="defaults to the probe beside the checkpoint")
    p.add_argument("--n-patches", type=int, default=40)
    p.add_argument("--no-tta", action="store_true", help="faster, but no longer the production code path")
    p.add_argument("--cache-dir", default=".ood_eval_cache",
                   help="per-photo forward passes, keyed by checkpoint hash")
    p.add_argument("--out", default=None, help="write the report, every photo's score included, as JSON")
    args = p.parse_args()

    photos = load_seg_dataset(Path(args.dataset))
    checkpoint = Path(args.checkpoint)
    try:
        cfg, cfg_source = split_config(checkpoint, args.config)
    except ValueError as e:
        sys.exit(f"refusing: {e}")
    print(f"config: {cfg_source}")
    _, classes_file = cfg.resolve_paths()
    classes = load_classes(classes_file)
    model, head = load_model(checkpoint, cfg.model_name, len(classes))
    probe = load_ood_probe(checkpoint, Path(args.probe) if args.probe else None, embedding_dim_of(head))
    if probe is None:
        sys.exit(f"No OOD probe at {args.probe or probe_path_for(checkpoint)}; fit one with coffeecv.fit_ood_probe")
    ckpt_sha = _sha(checkpoint)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    tta = False if args.no_tta else inference_tta_for(checkpoint, cfg.model_name)

    # The classifier's train split, by content: a segmenter positive copied from a pool photo was trained on.
    trained = {sha256_file(q) for q in id_photos(cfg, classes, "train")}

    def measure(path: str) -> Measured:
        try:
            _, embeds, _, diag = embed_photo(REPO_ROOT / path, cfg, model, head, args.n_patches, tta,
                                             cache_dir, ckpt_sha)
        except Unmeasurable:
            return Measured(None)
        return Measured(probe_score(embeds, probe), diag.get("seg_mask_empty"), diag.get("seg_fallback"))

    n_test = sum(e["split"] == "test" for e in photos)
    print(f"scoring {n_test} test photos of {args.dataset} with {'TTA' if tta else 'no TTA'}, "
          f"{args.n_patches} patches; the classifier's train split holds {len(trained)} photos\n")
    report = guard_report(photos, measure, trained,
                          min_area_frac=cfg.seg_min_area_frac if cfg.crop_method == "segment" else None)
    print(format_report(report))
    if args.out:
        Path(args.out).write_text(json.dumps({
            "checkpoint": str(checkpoint), "checkpoint_sha": ckpt_sha, "config_source": cfg_source,
            "ood_probe": probe["_path"], "dataset": args.dataset, "n_patches": args.n_patches, "tta": tta,
            **report}, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
