"""Scan photos without coffee beans with the live site's path and models, and copy each false positive to a review
folder (ticket ML-44 P1; D4-D6, D19). From the October script in the gitignored VERY_BIG_NEGATIVES/, brought up to the
live path.

    python scripts/find_false_positives.py PHOTOS BATCH [--checkpoint models/<live>.pt]   # rerun to resume

Each photo is read as the live site reads an upload (D5): its bytes canonicalized as the front does
(coffeecv.front_upload: canonical.FRONT_SETTINGS, the front's pixel ceilings) and read back to 8-bit sRGB, then
segmented and classified by the functions /analyze calls (infer.segment_decoded, infer.classify_segmented), with the
served checkpoint's card, OOD probe, reference and withheld classes, on PyTorch. A photo is a candidate (D4) when the
live site keeps the segmenter's mask (at least the card's seg_min_area_frac, 1.745%: no seg_fallback) or the OOD guard
lets it past (any verdict but a refusal): kind "segmenter", "guard" or "both"; else "none". The mask's area at any pixel
(mask_area_any) is recorded beside it: the area the live site counts, since segment_beans.mask_and_crop takes
mask_area_frac from the same mask's pixels before any crop, so seg_fallback is exactly mask_area_any under
seg_min_area_frac (or no pixel), on a fallback or not.

BATCH holds one batch (coffeecv.scan_batch): queue.txt (every file under PHOTOS, shuffled once), source.txt (PHOTOS, so
a batch folder never walks another folder's queue), results.csv (a row per photo answered), skipped.txt (a file the site
refuses before reading it, D19), errors.txt (one it cannot read or answer, with why) and review/ (each candidate's photo
and its overlay, copied: the originals stay in PHOTOS, plan finding 3). A rerun on the same BATCH carries on where the
last stopped. Ten errors in a row stop the run as a broken setup, and are not recorded, so a rerun reads them again;
Ctrl-C or SIGTERM finishes the current photo. The batch's counts by kind print at the end. The owner reviews the
candidates on the page `python -m coffeecv.negative_review BATCH` writes (P2).
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import signal
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from coffeecv import canonical, front_upload, readback  # noqa: E402
from coffeecv.scan_batch import RESULTS, REVIEW, flat_name  # noqa: E402

KINDS = ("segmenter", "guard", "both", "none")
MAX_ERRORS_IN_A_ROW = 10      # a broken setup rather than broken photos
OVERLAY_MAX_DIM = 1600
RESULTS_FIELDS = ["photo", "kind", "mask_area_any", "seg_fallback", "verdict", "probe", "seconds"]
REFUSED = "REFUSED"   # coffeecv.infer's refusals all start with it: out of distribution, unmeasurable


def candidate_kind(seg_fallback: bool, verdict: str) -> str:
    """D4's kind: "segmenter" when the live site keeps the mask (no seg_fallback: at least seg_min_area_frac of the
    photo), "guard" when the OOD guard lets the photo past (any verdict but a refusal, "NO ANSWER (withheld class)"
    included: plan finding 2), "both", or "none"."""
    masked, passed = not seg_fallback, not verdict.startswith(REFUSED)
    return {(True, True): "both", (True, False): "segmenter", (False, True): "guard", (False, False): "none"}[
        (masked, passed)]


def site_refuses(path: Path) -> str | None:
    """Why the live site refuses this file before reading it, as the front's check does (webapp/front/upload_check.py,
    check_service.py): not an accepted format (ADR 0034; the TIFF, D19) or over the upload size. None if it reads it."""
    limits = front_upload.limits()
    if path.stat().st_size > limits.max_upload_bytes:
        return f"over the front's {limits.max_upload_mb} MB upload limit"
    with open(path, "rb") as f:
        head = f.read(canonical.HEAD_BYTES)
    if canonical.recognise(head, path.name) is None:
        return "not an accepted format (ADR 0034): the live site refuses it"
    return None


def front_picture(data: bytes, name: str) -> np.ndarray:
    """The picture the live models read from an upload (D5): the front's canonical photo (front_upload.canonicalize),
    then read as /analyze reads it (decode_canonical, readback.to_srgb). Raises canonical.Unreadable (TooLarge
    included) where the front refuses."""
    made = front_upload.canonicalize(data, name)
    return readback.to_srgb(canonical.decode_canonical(made.canonical))


@dataclass(frozen=True)
class Answer:
    """What the live path says of one photo: the picture the models read (upright, 8-bit sRGB), the segmenter's mask
    at any pixel (bool, the picture's size), whether the live site drops it as under seg_min_area_frac (seg_fallback),
    the crop box it keeps (x, y, w, h; None on a fallback), the verdict and the probe's score (None without a probe)."""
    picture: np.ndarray
    mask: np.ndarray
    seg_fallback: bool
    box: list[int] | None
    verdict: str
    probe: float | None


class TooManyErrors(RuntimeError):
    """MAX_ERRORS_IN_A_ROW photos in a row could not be read or answered."""


def overlay(a: Answer) -> Image.Image:
    """The picture, its long side at most OVERLAY_MAX_DIM, the mask at any pixel tinted red and boxed in yellow: the
    live crop box, or on a fallback the mask's own bounds. Already upright: the canonical photo is turned (ADR 0033)."""
    h, w = a.mask.shape
    s = min(1.0, OVERLAY_MAX_DIM / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    im = Image.fromarray(a.picture).resize(size, Image.Resampling.BOX)
    m = np.asarray(Image.fromarray(a.mask.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)) > 0
    px = np.asarray(im, dtype=np.float32).copy()
    px[m] = px[m] * 0.5 + np.array([255, 0, 0]) * 0.5
    im = Image.fromarray(px.astype(np.uint8))
    box = a.box
    if box is None and a.mask.any():
        cols, rows = np.flatnonzero(a.mask.any(axis=0)), np.flatnonzero(a.mask.any(axis=1))
        box = [cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1]
    if box is not None:
        x, y, bw, bh = box
        lw = max(2, size[0] // 400)
        ImageDraw.Draw(im).rectangle([x * s - lw, y * s - lw, (x + bw) * s + lw, (y + bh) * s + lw],
                                     outline=(255, 255, 0), width=lw)
    return im


def _queue(photos: Path, batch: Path, log: Callable[[str], None]) -> list[str]:
    """The batch's list of photos, relative to `photos`, shuffled once (a stopped run's photos are a fair sample) and
    kept in queue.txt. A batch folder is for one photos folder (source.txt): a new batch gets a new folder."""
    source, queue = batch / "source.txt", batch / "queue.txt"
    if source.exists():
        if Path(source.read_text().strip()) != photos.resolve():
            raise ValueError(f"{batch} is the batch of {source.read_text().strip()}, not of {photos.resolve()}: "
                             f"give a new batch folder")
        return queue.read_text().splitlines()
    batch.mkdir(parents=True, exist_ok=True)
    names = sorted(p.relative_to(photos).as_posix() for p in photos.rglob("*") if p.is_file())
    random.Random(0).shuffle(names)
    queue.write_text("".join(n + "\n" for n in names))
    source.write_text(str(photos.resolve()) + "\n")
    log(f"queue: {len(names)} files listed in {queue}")
    return names


def _done(batch: Path) -> set[str]:
    """The photos a run already settled: answered (results.csv), skipped or in error."""
    done = set()
    for name in ("errors.txt", "skipped.txt"):
        if (batch / name).exists():
            done |= {line.split("\t", 1)[0] for line in (batch / name).read_text().splitlines() if line}
    if (batch / RESULTS).exists():
        with open(batch / RESULTS, newline="") as f:
            done |= {r["photo"] for r in csv.DictReader(f)}
    return done


def _append(path: Path, line: str) -> None:
    with open(path, "a") as f:
        f.write(line + "\n")


def _settle(batch: Path, streak: list[str]) -> None:
    """The held-back errors written to errors.txt: the run moved past them, so they are the photos' own."""
    for line in streak:
        _append(batch / "errors.txt", line)
    streak.clear()


def scan(photos: Path, batch: Path, analyze: Callable[[bytes, str], Answer], stop: Callable[[], bool] = lambda: False,
         log: Callable[[str], None] = print) -> Counter:
    """Every file under `photos`, in the batch's queue, through `analyze` (the live path, LivePath): a row in
    results.csv per photo answered, its candidate's photo and overlay copied to review/ (the original left in place);
    a file the site refuses in skipped.txt and one that cannot be read or answered in errors.txt, each with why. Resumes
    where a run stopped. Returns this batch's counts by kind, "skipped" and "errors"."""
    queue = _queue(photos, batch, log)
    done = _done(batch)
    todo = [n for n in queue if n not in done]
    review = batch / REVIEW
    review.mkdir(exist_ok=True)
    new_results = not (batch / RESULTS).exists()
    # A run of errors is held back from errors.txt until a photo is answered after it, or the run ends otherwise: a
    # stop at MAX_ERRORS_IN_A_ROW drops it, so a resume once the setup is fixed reads those photos again.
    streak: list[str] = []
    t_start, n_done = time.perf_counter(), 0
    with open(batch / RESULTS, "a", newline="") as rf:
        results = csv.DictWriter(rf, RESULTS_FIELDS)
        if new_results:
            results.writeheader()
        for i, rel in enumerate(todo):
            if stop():
                log(f"stopped: {len(todo) - i} left")
                break
            src = photos / rel
            reason = site_refuses(src)
            if reason is not None:
                _append(batch / "skipped.txt", f"{rel}\t{reason}")
                log(f"{rel}: skipped, {reason}")
                continue
            t0 = time.perf_counter()
            try:
                a = analyze(src.read_bytes(), src.name)
            except Exception as exc:   # noqa: BLE001 -- any failure on one photo is that photo's, listed with why
                streak.append(f"{rel}\t{type(exc).__name__}: {exc}")
                log(f"{rel}: ERROR {type(exc).__name__}: {exc}")
                if len(streak) >= MAX_ERRORS_IN_A_ROW:
                    raise TooManyErrors(f"{MAX_ERRORS_IN_A_ROW} errors in a row, a broken setup: none recorded, a "
                                        f"rerun reads them again; the last: {type(exc).__name__}: {exc}") from exc
                continue
            _settle(batch, streak)
            kind = candidate_kind(a.seg_fallback, a.verdict)
            if kind != "none":
                flat = flat_name(rel)
                shutil.copy2(src, review / flat)
                overlay(a).save(review / f"{flat}.overlay.jpg", quality=90)
            secs = time.perf_counter() - t0
            results.writerow({"photo": rel, "kind": kind, "mask_area_any": f"{a.mask.mean():.6f}",
                              "seg_fallback": int(a.seg_fallback), "verdict": a.verdict,
                              "probe": "" if a.probe is None else f"{a.probe:.4f}", "seconds": f"{secs:.2f}"})
            rf.flush()
            n_done += 1
            rate = (time.perf_counter() - t_start) / n_done
            left = len(todo) - i - 1
            log(f"{rel}: {kind} (mask {a.mask.mean():.4f}{', fallback' if a.seg_fallback else ''}; {a.verdict}) "
                f"{secs:.1f}s | {left} left, ~{left * rate / 3600:.1f} h")
    _settle(batch, streak)
    return summary(batch)


def summary(batch: Path) -> Counter:
    """The batch's counts so far: by kind, "skipped" and "errors"."""
    counts = Counter({k: 0 for k in KINDS})
    if (batch / RESULTS).exists():
        with open(batch / RESULTS, newline="") as f:
            counts.update(r["kind"] for r in csv.DictReader(f))
    for key, name in (("skipped", "skipped.txt"), ("errors", "errors.txt")):
        path = batch / name
        counts[key] = sum(1 for line in path.read_text().splitlines() if line) if path.exists() else 0
    return counts


def served() -> tuple[Path, int]:
    """The checkpoint webapp/app.py serves by default and the patches it classifies a photo by (N_PATCHES), read from
    the app's source: importing it would boot the service."""
    app = (REPO / "webapp" / "app.py").read_text()
    checkpoint = re.search(r'"COFFEE_CV_CHECKPOINT", "([^"]+)"', app)[1]
    return REPO / checkpoint, int(re.search(r"^N_PATCHES = (\d+)", app, re.M)[1])


class _MaskKeeper:
    """The segmenter the live path runs, keeping the mask it last predicted: segment_decoded drops a mask under
    seg_min_area_frac (seg_fallback), whose area at any pixel D4 records beside the verdict."""

    def __init__(self, segmenter):
        self._segmenter, self.mask = segmenter, None

    def predict_mask(self, rgb: np.ndarray) -> np.ndarray:
        self.mask = self._segmenter.predict_mask(rgb)
        return self.mask

    def __getattr__(self, name):
        return getattr(self._segmenter, name)


class LivePath:
    """/analyze's path on PyTorch (D5 (a)): the front's picture (front_picture), then infer.segment_decoded and
    infer.classify_segmented with the checkpoint's config (its card's), probe, reference and withheld classes, its own
    TTA setting (off for the live model) and the app's patch count. The functions are the ones /analyze calls; only
    the runtime differs (PyTorch here, LiteRT on the site)."""

    def __init__(self, checkpoint: Path, n_patches: int):
        from coffeecv.class_list import load_classes
        from coffeecv.config import REPO_ROOT
        from coffeecv.infer import (TorchClassifier, config_for_checkpoint, inference_tta_for, load_model,
                                    load_ood_probe, load_ood_reference, segmenter_for, withheld_classes_for)
        self.cfg, source = config_for_checkpoint(checkpoint, None)
        classes = load_classes(REPO_ROOT / self.cfg.classes_file)
        self.class_ids, self.class_labels = list(classes.keys), dict(classes.labels)
        self.classifier = TorchClassifier(*load_model(checkpoint, self.cfg.model_name, len(self.class_ids)))
        self.withheld = withheld_classes_for(checkpoint, self.class_ids)
        self.ref = load_ood_reference(checkpoint, self.classifier.embedding_dim)
        self.probe = load_ood_probe(checkpoint, embedding_dim=self.classifier.embedding_dim)
        if self.ref is None or self.probe is None:
            raise SystemExit(f"{checkpoint.name}: no OOD reference or probe beside it; the live site has both")
        self.tta = inference_tta_for(checkpoint, self.cfg.model_name)
        if self.cfg.crop_method != "segment":
            raise SystemExit(f"{checkpoint.name} crops by {self.cfg.crop_method!r}, not the segmenter")
        self.segmenter = _MaskKeeper(segmenter_for(self.cfg))
        self.n_patches = n_patches
        self.description = (f"{checkpoint.name} ({source}); segmenter {self.cfg.seg_decoder}, live threshold "
                            f"{self.cfg.seg_min_area_frac}; withheld {sorted(self.withheld)}; TTA {self.tta}; "
                            f"{n_patches} patches")

    def __call__(self, data: bytes, name: str) -> Answer:
        from coffeecv.infer import classify_segmented, segment_decoded
        picture = front_picture(data, name)
        self.segmenter.mask = None
        seg = segment_decoded(picture, self.cfg, segmenter=self.segmenter)
        entry = classify_segmented(seg, self.cfg, self.class_ids, self.class_labels, self.classifier, self.ref,
                                   n_patches=self.n_patches, tta=self.tta, probe=self.probe, withheld=self.withheld)
        box = None if seg.crop_info is None else list(seg.crop_info["box"])
        return Answer(picture, self.segmenter.mask, seg.seg_fallback, box, entry["verdict"],
                      (entry.get("ood") or {}).get("probe"))


def main() -> None:
    checkpoint, n_patches = served()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path, help="the folder of photos to scan (read only; searched recursively)")
    ap.add_argument("batch", type=Path, help="this batch's folder: its queue, results, errors and review/; "
                                             "give the same one to resume, a new one for a new batch")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help=f"default: the one webapp/app.py serves, {checkpoint.relative_to(REPO)}")
    args = ap.parse_args()
    if not args.photos.is_dir():
        raise SystemExit(f"{args.photos} is not a folder")
    if args.batch.resolve().is_relative_to(args.photos.resolve()):
        raise SystemExit("the batch folder must be outside the photos folder")

    stopping = []

    def request_stop(signum, frame):
        stopping.append(signum)
        print(f"signal {signum}: stopping after the current photo", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    live = LivePath(args.checkpoint or checkpoint, n_patches)
    print(f"live path: {live.description}", flush=True)
    try:
        counts = scan(args.photos, args.batch, live, stop=lambda: bool(stopping), log=lambda s: print(s, flush=True))
    except TooManyErrors as exc:
        raise SystemExit(str(exc)) from exc
    print("batch so far: " + ", ".join(f"{k} {counts[k]}" for k in (*KINDS, "skipped", "errors"))
          + f"; candidates in {args.batch / REVIEW}", flush=True)


if __name__ == "__main__":
    main()
