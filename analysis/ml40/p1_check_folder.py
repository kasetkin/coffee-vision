"""ML-40 P1's check of the inspection folder (plan §3, §11): every file p1_dump_inputs.py wrote decodes to the model
input it stands for within 1/131,070, and is tagged lossless 16-bit sRGB. Research only, like the dump.

    python analysis/ml40/p1_check_folder.py [--labels pass17] [--jobs 3] [--out tmp/ml40_seg_input] [--data-root .]

frame/: each segmenter-dataset photo's model_io.sam_frame made again from its canonical photo and compared with its
file; a photo with no file is counted missing. augmented/: the augmentation stream replayed from the start (the same
seed, order and pipeline as the dump, TrainSet.sample) and each draw compared with its file. Prints the report, which
the run's record keeps as analysis/ml40/p1_check.txt.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagecodecs
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import p1_dump_inputs as d  # noqa: E402
from coffeecv import canonical as cn  # noqa: E402
from coffeecv import model_io  # noqa: E402
from coffeecv.canonical_store import canonical_for  # noqa: E402
from coffeecv.config import RunConfig  # noqa: E402
from coffeecv.jxl_header import read_header  # noqa: E402
from coffeecv.seg_dataset import load_seg_dataset  # noqa: E402
from coffeecv.seg_finetune import FtParams, build_augment  # noqa: E402

BOUND = 1 / 131070
TAG = (16, False, False, "sRGB", "sRGB", "D65")


def _compare(path: Path, frame: np.ndarray) -> tuple[float, bool]:
    """(the largest difference between the file and the frame, whether its header is TAG's)."""
    data = path.read_bytes()
    h = read_header(data)
    tag = (h.bits_per_sample, h.float_sample, h.xyb_encoded, h.colour.primaries, h.colour.transfer, h.colour.white_point)
    back = imagecodecs.jpegxl_decode(data, numthreads=1).astype(np.float64) / d.LEVELS
    if back.shape != frame.shape:
        return float("inf"), tag == TAG
    return float(np.abs(back - frame).max()), tag == TAG


def _check_frame(job) -> tuple[str, float | None, bool]:
    e, out, root, side = job
    path = d.frame_path(out, e)
    if not path.exists():
        return e["path"], None, False
    rgb = cn.load_canonical(canonical_for(root / e["path"], e["sha256"]).read_bytes(), numthreads=1)
    diff, tagged = _compare(path, model_io.sam_frame(rgb, side)[0])
    return e["path"], diff, tagged


def _check_augmented(job) -> tuple[str, float | None, bool]:
    rgb, side, path = job
    if not path.exists():
        return path.name, None, False
    diff, tagged = _compare(path, model_io.sam_frame(rgb, side)[0])
    return path.name, diff, tagged


def _summary(what: str, results: list[tuple[str, float | None, bool]], expected: int) -> list[str]:
    have = [r for r in results if r[1] is not None]
    worst = max(have, key=lambda r: r[1], default=None)
    over = [r for r in have if r[1] > BOUND]
    lines = [f"{what}: {len(have)} files of {expected} expected, {expected - len(have)} missing",
             f"  largest difference from the model input: {worst[1]:.5e} ({worst[0]})" if worst else "  no files",
             f"  bound 1/131,070 = {BOUND:.5e}: {len(over)} files over it" + (f", e.g. {over[0][0]}" if over else ""),
             f"  tagged lossless 16-bit sRGB: {sum(r[2] for r in have)} of {len(have)}"]
    return lines


def check_frames(out: Path, root: Path, side: int, jobs: int) -> list[str]:
    ents = load_seg_dataset()
    with ProcessPoolExecutor(jobs, mp_context=d.SPAWN) as pool:
        res = list(pool.map(_check_frame, [(e, out, root, side) for e in ents], chunksize=4))
    stray = {p.stem for p in out.glob("frame/*/*.jxl")} - {Path(e["path"]).stem for e in ents}
    return _summary("frame", res, len(ents)) + [f"  files not in the dataset: {len(stray)}"]


def check_augmented(out: Path, session: str, root: Path, side: int, spec, jobs: int) -> list[str]:
    rows = d.training_rows(session, root)
    order = np.random.default_rng(d.SEED).permutation(len(rows))
    aug = build_augment(spec, d.SEED)
    res, batch = [], max(2 * jobs, 4)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(jobs, mp_context=d.SPAWN) as pool:
        for s in range(0, len(rows), batch):
            idx = [int(i) for i in order[s:s + batch]]
            loaded = list(pool.map(d._load_training_photo, [(rows[i], side) for i in idx]))
            drawn = [ts.sample(0, aug)[0] for ts in loaded]
            paths = [out / "augmented" / f"{Path(rows[i]['path']).stem}.jxl" for i in idx]
            res += list(pool.map(_check_augmented, [(rgb, side, p) for rgb, p in zip(drawn, paths)]))
            if (s // batch) % 20 == 0:
                print(f"  augmented {s + len(idx)}/{len(rows)}  {time.perf_counter() - t0:.0f} s", file=sys.stderr,
                      flush=True)
    return _summary(f"augmented ({session}, seed {d.SEED})", res, len(rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", help="the session the augmented draws came from; omitted, augmented/ is not checked")
    ap.add_argument("--skip-frame", action="store_true", help="check augmented/ only")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=d.OUT)
    ap.add_argument("--data-root", type=Path, default=d.REPO_ROOT)
    a = ap.parse_args(argv)
    os.nice(10)
    cfg = RunConfig.from_params_yaml()
    root = a.data_root.resolve()
    lines = ["ML-40 P1: the inspection folder against the model input (analysis/ml40/p1_check_folder.py)"]
    if not a.skip_frame:
        lines += check_frames(a.out, root, d.side_of(cfg.seg_weights), a.jobs)
    if a.labels:
        p = FtParams.from_config(cfg)
        lines += check_augmented(a.out, a.labels, root, d.side_of(p.weights), p.augment, a.jobs)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
