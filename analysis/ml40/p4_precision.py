"""ML-40 P4 (D8): float16 training frames in memory, or float32 from disk?

    PYTHONPATH=. nice -n 19 python analysis/ml40/p4_precision.py --root /workspace --jobs 3

On pass17's training photos (labels.csv rows of the train split, accepted or negative: what TrainSet holds), each
read as the models read it (canonical_store.load_for_record) and resized to the encoder's frame by serving's
model_io.sam_resize (float32, no rounding):

- float16's error against that float32 frame: the largest and the mean, in 8-bit levels (x 255);
- per sample, the mean absolute change, in levels over the photo's pixels, that seg_ft.augment makes with its spatial
  transforms removed (every albumentations DualTransform; what is left changes values only), applied to the float32
  frame in one stream seeded by the run's seed (42), the photos in labels.csv order; the median over samples;
- the share of samples no value transform touched (the output equal to the input);
- which value transforms return 8-bit steps on float input: each alone at p 1 on the first three frames, its output
  on the 1/255 grid everywhere (within 1e-3 of a level) where the input was not.

D8's rule, in the report's last line: float16 if the median change is at least 100 times float16's largest error,
float32 frames from disk otherwise. Writes analysis/ml40/p4_precision.txt.
"""
from __future__ import annotations

import argparse
import csv
import platform
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from coffeecv import augment, model_io
from coffeecv.canonical_store import load_for_record
from coffeecv.config import REPO_ROOT, RunConfig

OUT = Path(__file__).with_suffix(".txt")
SESSION = "pass17"
SEED = 42                    # P5's first seed; the run's augmentation stream starts from it
FRAME = 1024                 # XL0's encoder frame (seg_finetune.encoder_frame)
RULE = 100                   # D8: the median change must be at least RULE x float16's largest error
GRID_TOL = 1e-3              # in levels: an output this close to k/255 everywhere came through 8 bits


def training_rows(root: Path) -> list[dict]:
    rows = list(csv.DictReader(open(root / "data" / "ml5_labels" / SESSION / "labels.csv")))
    return [r for r in rows if r["split"] == "train" and r["status"] in ("accepted", "negative")]


def frame_of(args: tuple[str, str]) -> np.ndarray:
    path, sha = args
    return model_io.sam_resize(load_for_record(path, sha), FRAME)


def flat(spec):
    for t in spec:
        if t["transform"] in ("OneOf", "SomeOf", "Sequential"):
            yield from flat(t["args"]["transforms"])
        else:
            yield t


def value_only(spec, A) -> tuple[list[dict], list[str]]:
    """seg_ft.augment without its spatial transforms (top level), and the names removed."""
    keep, dropped = [], []
    for t in spec:
        cls = getattr(A, t["transform"])
        (dropped if issubclass(cls, A.DualTransform) else keep).append(t)
    return keep, [t["transform"] for t in dropped]


def off_grid(x: np.ndarray) -> float:
    v = x.astype(np.float64) * 255
    return float(np.abs(v - np.rint(v)).max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="the checkout holding data/ and dataset/")
    ap.add_argument("--jobs", type=int, default=2, help="processes reading and resizing photos")
    ap.add_argument("--limit", type=int, help="the first N photos only (a trial)")
    args = ap.parse_args()
    A = augment.albumentations()
    spec = RunConfig.from_params_yaml().seg_ft["augment"]
    values, spatial = value_only(spec, A)
    pipe = augment.build(values, where="seg_ft.augment (value transforms)", seed=SEED)
    singles = {t["transform"]: augment.build([dict(t, p=1.0)], where=t["transform"], seed=SEED) for t in flat(values)}
    rows = training_rows(args.root)[:args.limit]
    jobs = [(str(args.root / r["path"]), r["photo_sha256"]) for r in rows]

    f16_max, f16_sum, n_px = 0.0, 0.0, 0
    change, untouched = [], 0
    stepped = {k: [] for k in singles}
    input_off = []
    with Pool(args.jobs) as pool:
        for i, f in enumerate(pool.imap(frame_of, jobs, chunksize=4)):
            err = np.abs(f.astype(np.float16).astype(np.float32) - f) * 255
            f16_max = max(f16_max, float(err.max()))
            f16_sum += float(err.sum(dtype=np.float64))
            n_px += err.size
            out = pipe(image=f.copy())["image"]
            if out.shape != f.shape or out.dtype != np.float32:
                raise ValueError(f"the value pipeline changed a frame {f.shape} float32 -> {out.shape} {out.dtype}")
            d = float(np.abs(out.astype(np.float64) - f).mean() * 255)
            change.append(d)
            untouched += d == 0.0
            if i < 3:
                input_off.append(off_grid(f))
                for k, s in singles.items():
                    stepped[k].append(off_grid(s(image=f.copy())["image"]))
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)

    change_a = np.asarray(change)
    med = float(np.median(change_a))
    bar = RULE * f16_max
    choice = "float16 in RAM" if med >= bar else "float32 from disk"
    q = np.percentile(change_a, [10, 25, 75, 90])
    lines = [
        "ML-40 P4 (D8): the training frame's precision. Written by analysis/ml40/p4_precision.py.",
        f"photos: {len(jobs)} training photos of {SESSION} (train split, accepted or negative), canonical photos read "
        f"as the models read them, resized to {FRAME} by model_io.sam_resize (float32)",
        f"albumentations {augment.version()}, numpy {np.__version__}, python {platform.python_version()}",
        "",
        "float16 against float32, in 8-bit levels, over every pixel of every frame:",
        f"  largest error {f16_max:.6f}   mean error {f16_sum / n_px:.6f}",
        "",
        f"seg_ft.augment with its spatial transforms removed ({', '.join(spatial)}), seed {SEED}, one stream in "
        "labels.csv order; per sample, the mean absolute change over the photo's pixels, in levels:",
        f"  median {med:.4f}   p10 {q[0]:.4f}  p25 {q[1]:.4f}  p75 {q[2]:.4f}  p90 {q[3]:.4f}   "
        f"min {change_a.min():.4f}  max {change_a.max():.4f}",
        f"  untouched by any value transform: {untouched} of {len(change)} ({untouched / len(change):.1%})",
        "",
        "value transforms that return 8-bit steps on float input (each alone at p 1 on the first "
        f"{len(input_off)} frames; largest distance from the 1/255 grid, in levels; input's own: "
        f"{', '.join(f'{v:.3f}' for v in input_off)}):",
        *[f"  {k:<20} {', '.join(f'{v:.4f}' for v in vs)}   "
          f"{'8-bit steps' if max(vs) < GRID_TOL else 'float'}" for k, vs in stepped.items()],
        "",
        f"D8's rule: float16 if the median change ({med:.4f} levels) >= {RULE} x float16's largest error "
        f"({RULE} x {f16_max:.6f} = {bar:.4f} levels); else float32 from disk. "
        f"{med:.4f} {'>=' if med >= bar else '<'} {bar:.4f}: {choice}.",
    ]
    text = "\n".join(lines) + "\n"
    if args.limit is None:
        OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
