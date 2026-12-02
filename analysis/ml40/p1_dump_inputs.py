"""ML-40 P1 (ticket D9): the inspection folder, the segmenter's model input written out as lossless 16-bit sRGB JPEG XL
(effort 7) for the owner to look at. Research only: nothing imports it, no DVC stage runs it, and it writes nothing
but the folder (git-ignored, not in DVC).

    python analysis/ml40/p1_dump_inputs.py --what frame [--jobs 3]
        every photo of labels/ml5/seg_dataset.yaml -> <out>/frame/<split>/<stem>.jxl: serving's model input,
        model_io.sam_frame of the photo as the models read it (its canonical photo's model picture,
        canonical.load_canonical), at serving's encoder side (params.yaml seg_weights)
    python analysis/ml40/p1_dump_inputs.py --what augmented --labels pass17 [--jobs 3]
        each training photo of the session (train and neg_train roles; pending and dropped photos left out) ->
        <out>/augmented/<stem>.jxl: one draw of the fine-tune's pipeline, seg_finetune.TrainSet.sample with
        seg_finetune.build_augment(seg_ft.augment, seed 42) on the training frame (serving's resize, held as P4
        holds it), then padded (pad_frame), as seg_finetune.frame_input feeds the encoder. The photos are drawn in the order np.random.default_rng(42).permutation gives, one augmentation
        stream through them all.

Both stop before SAM's mean and standard deviation scaling (model_io._to_chw_normalised), the one step left between a
file and the encoder. The only change from the in-memory frame is round(x * 65535) to uint16, so a file decodes to its
frame within 1/131,070. <out> defaults to tmp/ml40_seg_input/ and gets a README.txt.

Resumable: a frame file already written is skipped (each is written whole, then renamed); the augmented dump keeps
the augmentation stream's state after each batch in <out>/augmented/state.pkl, refused if the session, its labels,
the pipeline, the seed or the side have changed since. --data-root is the checkout holding dataset/, data/canonical/
and data/ml5_labels/ (default this one; a git worktree points it at the main checkout). The process lowers its own
CPU priority (nice 10) so that the dump yields to whatever else this machine runs; it ranks nothing against the live
site (.out-of-scope/cpu-priority-for-sweeps.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagecodecs
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coffeecv import augment, model_io  # noqa: E402
from coffeecv import canonical as cn  # noqa: E402
from coffeecv.canonical_store import canonical_for  # noqa: E402
from coffeecv.config import REPO_ROOT, RunConfig  # noqa: E402
from coffeecv.repo_files import read_csv  # noqa: E402
from coffeecv.sam_loader import variant_of  # noqa: E402
from coffeecv.seg_dataset import load_seg_dataset  # noqa: E402
from coffeecv.seg_finetune import ROLES, TRAIN_ROLES, FtParams, TrainSet, build_augment  # noqa: E402

SPAWN = multiprocessing.get_context("spawn")     # not fork: torch's threads are running by the time a pool starts
OUT = REPO_ROOT / "tmp" / "ml40_seg_input"
SEED = 42                       # D9: the draw at seed 42
EFFORT = 7                      # D9
LEVELS = 65535                  # 16 bits


def side_of(weights: str) -> int:
    """The encoder's input side for a weights path: 512 for L*, 1024 for XL* (sam_loader; model.image_size[1])."""
    return 1024 if variant_of(weights).startswith("xl") else 512


def augment_spec() -> tuple:
    return FtParams.from_config(RunConfig.from_params_yaml()).augment


def encode_frame(frame: np.ndarray, numthreads: int = 1) -> bytes:
    """A model input before the scaling, float32 H x W x 3 in [0, 1], as lossless 16-bit sRGB JPEG XL: round(x *
    65535), the one change, so it decodes to the frame within 1/131,070."""
    if frame.dtype != np.float32 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"a frame is float32 H x W x 3, not {frame.dtype} {frame.shape}")
    if not (float(frame.min(initial=0)) >= 0 and float(frame.max(initial=0)) <= 1):
        raise ValueError("a frame's values lie in [0, 1]")
    q = np.rint(frame.astype(np.float64) * LEVELS).astype(np.uint16)
    return imagecodecs.jpegxl_encode(q, lossless=True, effort=EFFORT, bitspersample=16,
                                     primaries=imagecodecs.JPEGXL.PRIMARIES.SRGB,
                                     transfer=imagecodecs.JPEGXL.TRANSFER_FUNCTION.SRGB, numthreads=numthreads)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


# ---------------------------------------------------------------- frame: serving's model input

def frame_path(out: Path, e: dict) -> Path:
    return out / "frame" / e["split"] / f"{Path(e['path']).stem}.jxl"


def _dump_one_frame(job: tuple[dict, Path, Path, int]) -> str:
    e, out, data_root, side = job
    rgb = cn.load_canonical(canonical_for(data_root / e["path"], e["sha256"]).read_bytes(), numthreads=1)
    frame, _ = model_io.sam_frame(rgb, side)
    _write(frame_path(out, e), encode_frame(frame))
    return e["path"]


def dump_frames(entries: list[dict], out: Path, data_root: Path, side: int, jobs: int) -> int:
    """Each entry's serving model input to out/frame/<split>/<stem>.jxl, skipping those written; the count written."""
    todo = [e for e in entries if not frame_path(out, e).exists()]
    print(f"frame: {len(entries) - len(todo)} of {len(entries)} already written, {len(todo)} to do, {jobs} jobs",
          flush=True)
    t0, n = time.perf_counter(), 0
    with ProcessPoolExecutor(jobs, mp_context=SPAWN) as pool:
        for n, _ in enumerate(pool.map(_dump_one_frame, [(e, out, data_root, side) for e in todo]), 1):
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)
    return n


# ---------------------------------------------------------------- augmented: one draw of the fine-tune's pipeline

def training_rows(session: str, data_root: Path) -> list[dict]:
    """The session's training photos with a label (train and neg_train roles), paths absolute under data_root.
    Pending and dropped photos are left out: until the session is complete, seg_finetune.label_rows refuses it."""
    rows = read_csv(data_root / "data" / "ml5_labels" / session / "labels.csv")
    out = []
    for r in rows:
        role = ROLES.get((r["status"], r["split"]))
        if role in TRAIN_ROLES:
            out.append({**r, "role": role, "path": str(data_root / r["path"]), "mask": str(data_root / r["mask"])})
    return out


def _fingerprint(rows: list[dict], side: int, spec, seed: int) -> str:
    h = hashlib.sha256(json.dumps({"side": side, "spec": spec, "seed": seed, "albumentations": augment.version()},
                                  sort_keys=True, default=list).encode())
    for r in rows:
        h.update(f"{r['id']} {r['photo_sha256']} {r['mask_sha256']} {r['role']}\n".encode())
    return h.hexdigest()


def _load_training_photo(job: tuple[dict, int]) -> TrainSet:
    row, side = job
    return TrainSet([row], side)


def pad_frame(frame01: np.ndarray, side: int) -> np.ndarray:
    """A training draw (TrainSet.sample's photo: float32 in [0, 1], already at serving's resize since ML-40 P4)
    padded with zeros at the bottom and right to side x side, as seg_finetune.frame_input pads it."""
    ih, iw = frame01.shape[:2]
    frame = np.zeros((side, side, 3), dtype=np.float32)
    frame[:ih, :iw] = frame01
    return frame


def _write_augmented(job: tuple[np.ndarray, int, Path]) -> None:
    frame01, side, path = job
    _write(path, encode_frame(pad_frame(frame01, side)))


def dump_augmented(rows: list[dict], out: Path, side: int, spec, seed: int, jobs: int,
                   stop_after: int | None = None, session: str = "") -> int:
    """One augmented draw of each row to out/augmented/<stem>.jxl, in the seed's order, resumed from state.pkl;
    stops once `stop_after` photos are written in all (a test's interruption). The count written in this call."""
    folder = out / "augmented"
    folder.mkdir(parents=True, exist_ok=True)
    state_file = folder / "state.pkl"
    fp = _fingerprint(rows, side, spec, seed)
    order = np.random.default_rng(seed).permutation(len(rows))
    aug = build_augment(spec, seed)
    done = 0
    if state_file.exists():
        state = pickle.loads(state_file.read_bytes())
        if state["fingerprint"] != fp:
            raise SystemExit(f"{state_file} is another dump's (session, labels, pipeline, seed or side differ): "
                             f"delete {folder} to start over")
        done = state["done"]
        aug.set_rng_state(state["augment_rng"])
    end = len(rows) if stop_after is None else min(len(rows), stop_after)
    print(f"augmented: {done} of {len(rows)} already written, {max(end - done, 0)} to do, {jobs} jobs", flush=True)
    t0, start = time.perf_counter(), done
    batch = max(2 * jobs, 4)
    with ProcessPoolExecutor(jobs, mp_context=SPAWN) as pool:
        while done < end:
            idx = [int(i) for i in order[done:min(done + batch, end)]]
            loaded = list(pool.map(_load_training_photo, [(rows[i], side) for i in idx]))
            drawn = [ts.sample(0, aug)[0] for ts in loaded]
            names = [folder / f"{Path(rows[i]['path']).stem}.jxl" for i in idx]
            list(pool.map(_write_augmented, [(rgb, side, p) for rgb, p in zip(drawn, names)]))
            done += len(idx)
            part = state_file.with_name("state.pkl.part")
            part.write_bytes(pickle.dumps({"fingerprint": fp, "done": done, "augment_rng": aug.rng_state(),
                                           "session": session, "n": len(rows)}))
            os.replace(part, state_file)
            print(f"  {done}/{len(rows)}  {time.perf_counter() - t0:.0f} s", flush=True)
    return done - start


# ---------------------------------------------------------------- the folder's README

README = """\
ML-40's inspection folder (ticket D9, plan P1): what the segmenter is fed. Written by
analysis/ml40/p1_dump_inputs.py; not published, not in DVC.

frame/<split>/<stem>.jxl
    Serving's model input for every photo of labels/ml5/seg_dataset.yaml ({n_frame} photos): the photo as the models
    read it (its canonical photo's model picture, 8-bit sRGB), resized so its long side is {side} px (PIL's bilinear,
    float, model_io.sam_resize) and padded with black at the bottom and right to {side} x {side}
    (model_io.sam_frame). The fine-tune's validation photos are encoded this way too.
augmented/<stem>.jxl
    One draw of the fine-tune's augmentation (params.yaml seg_ft.augment, seed {seed}) of each training photo with an
    accepted label in session {session} ({n_aug} photos, pending and dropped ones left out): the photo at the frame as
    seg_finetune.TrainSet holds it (serving's resize, model_io.sam_resize, at float16), augmented by TrainSet.sample,
    then padded as above. The draws run in one stream in the order np.random.default_rng({seed}).permutation gives.

Every file is lossless JPEG XL, 16-bit sRGB, effort 7: round(x * 65535) of the float frame, so it decodes to the frame
within 1/131,070. After this the encoder's input is only SAM's mean and standard deviation scaling, per channel:
(x - mean) / std, padding left at zero. The black padding is part of what the model sees.
"""


def write_readme(out: Path, side: int) -> None:
    """out/README.txt, its counts from the files there and the augmented draws' session from their state."""
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "augmented" / "state.pkl"
    session = pickle.loads(state_file.read_bytes())["session"] if state_file.exists() else "(none yet)"
    (out / "README.txt").write_text(README.format(
        n_frame=sum(1 for _ in out.glob("frame/*/*.jxl")), n_aug=sum(1 for _ in out.glob("augmented/*.jxl")),
        side=side, seed=SEED, session=session))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["frame", "augmented"], required=True)
    ap.add_argument("--labels", help="the labelling session the augmented draws come from (data/ml5_labels/<session>)")
    ap.add_argument("--jobs", type=int, default=2, help="worker processes")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT,
                    help="the checkout holding dataset/, data/canonical/ and data/ml5_labels/")
    a = ap.parse_args(argv)
    os.nice(10)
    cfg = RunConfig.from_params_yaml()
    root = a.data_root.resolve()
    if a.what == "frame":
        if a.labels:
            ap.error("--labels is for --what augmented")
        side = side_of(cfg.seg_weights)
        dump_frames(load_seg_dataset(), a.out, root, side, a.jobs)
        write_readme(a.out, side)
    else:
        if not a.labels:
            ap.error("--what augmented needs --labels <session>")
        p = FtParams.from_config(cfg)
        side = side_of(p.weights)
        rows = training_rows(a.labels, root)
        dump_augmented(rows, a.out, side, p.augment, SEED, a.jobs, session=a.labels)
        write_readme(a.out, side)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
