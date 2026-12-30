"""ML-48 P1: averages of ML-47's saved mask decoders, and how far apart the decoders are. Nothing is trained.

    python -m analysis.ml48.average_decoders make                 # every recipe of the plan -> outputs/ml48/decoders/
    python -m analysis.ml48.average_decoders distances --to F     # the ticket's §2, all ten runs

An average is the weighted mean of each weight over its sources, in float64, saved as float32 in a finished model's
format (seg_finetune.checkpoint), so any tool that loads a segmenter loads it. Beside the files, averages.json names each
one's sources: run, epoch, weight and sha256. Sources with other base weights, output or prompt are refused.

The recipes (D2-D4, D7), fixed before any was scored. The kept epoch and the five best are by D21's score, F2 at 1%, from
the runs' photo results; epoch 0, a run's start, is never a source.
    last10_<run>    the last ten epochs                 half2_<run>   the epochs after the middle of those that ran
    best5_<run>     the five best by the score          bestA_, bestB_<run>   the five best on one half of the photos (R1)
    mid_<run>+<run> the kept epochs of two runs of a side (R2)     cross_s<seed>   of a seed's refined and fresh run (D4)
    kept5_<side>    the five runs' kept epochs          half5_<side>  their half2 averages, each run weighing the same
    ..._no<seed>    the same without one run (R3)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.repo_files import atomic_write
from coffeecv.sam_loader import build_sam
from coffeecv.seg_dataset import load_seg_dataset

SEEDS = (42, 123, 7, 1, 2)
SHORT = (("refined", 42), ("refined", 123), ("fresh", 42))      # stopped early (R4)
PREFIX = {"refined": "xl0_v10r_s", "fresh": "xl0_v10_s"}
THRESHOLD, BETA = 0.01, 2.0                                       # ML-47 D21
OUT = REPO_ROOT / "outputs" / "ml48"
START = "xl0_v8"
SAME = ("base_weights_sha256", "output", "prompt")
Source = tuple[str, int, float]                                   # run, epoch, weight


def run_name(side: str, seed: int) -> str:
    return f"{PREFIX[side]}{seed}"


RUNS = [run_name(side, s) for side in PREFIX for s in SEEDS]


def epoch_file(run: str, epoch: int) -> Path:
    return ft.EPOCHS_ROOT / run / f"epoch_{epoch:02d}.pt"


def photos_of(run: str) -> dict:
    return json.loads(ft.photos_file(ft.MODEL_DIR / f"{run}.pt").read_text())


# ---------------------------------------------------------------- which epochs

def halves(ids: dict[str, list[str]], group_of: dict[str, str], seed: int = 48) -> dict[str, dict[str, list[int]]]:
    """{"A" | "B": {role: indices into ids[role]}}: each role's photos in two halves, a group whole in one (R1)."""
    rng, out = np.random.default_rng(seed), {"A": {}, "B": {}}
    for role, names in ids.items():
        groups: dict[str, list[int]] = {}
        for i, n in enumerate(names):
            groups.setdefault(group_of[n], []).append(i)
        order = [list(groups)[i] for i in rng.permutation(len(groups))]
        half: dict[str, list[int]] = {"A": [], "B": []}
        for g in sorted(order, key=lambda g: -len(groups[g])):
            half["A" if len(half["A"]) <= len(half["B"]) else "B"] += groups[g]
        for h, members in half.items():
            out[h][role] = sorted(members)
    return out


def validation_halves(ids: dict[str, list[str]]) -> dict[str, dict[str, list[int]]]:
    group = {e["path"]: e["group"] for e in load_seg_dataset()}
    return halves(ids, {r["id"]: group[r["path"]] for r in ft.label_rows("pass20") if r["role"] in ft.SELECT_ROLES})


def part(epoch: dict, half: dict[str, list[int]] | None) -> dict[str, list[float]]:
    if half is None:
        return epoch
    return {k: [epoch[k][i] for i in half["neg_select" if k == "neg_area" else "val"]] for k in
            ("val_area", "val_iou", "neg_area")}


def best_epochs(epochs: list[dict], n: int, half: dict[str, list[int]] | None = None) -> list[int]:
    """The n best epochs, best first, an earlier one first on a tie as in training."""
    ran = [e for e in epochs if e["epoch"] > 0]
    ran.sort(key=lambda e: (-ft.selection_score(part(e, half), THRESHOLD, BETA)["score"], e["epoch"]))
    return [e["epoch"] for e in ran[:n]]


def equal(run: str, epochs: list[int], share: float = 1.0) -> list[Source]:
    return [(run, e, share / len(epochs)) for e in epochs]


def recipes(photos: dict[str, dict], half: dict[str, dict[str, list[int]]]) -> dict[str, list[Source]]:
    out: dict[str, list[Source]] = {}
    kept, second = {}, {}
    for run in RUNS:
        epochs = photos[run]["epochs"]
        last = epochs[-1]["epoch"]
        kept[run] = best_epochs(epochs, 1)[0]
        second[run] = [e for e in range(1, last + 1) if e > last / 2]
        out[f"last10_{run}"] = equal(run, list(range(last - 9, last + 1)))
        out[f"half2_{run}"] = equal(run, second[run])
        out[f"best5_{run}"] = equal(run, best_epochs(epochs, 5))
        for h in half:
            out[f"best{h}_{run}"] = equal(run, best_epochs(epochs, 5, half[h]))
    for side in PREFIX:
        runs = [run_name(side, s) for s in SEEDS]
        for a, b in itertools.combinations(runs, 2):
            out[f"mid_{a}+{b}"] = [(a, kept[a], 0.5), (b, kept[b], 0.5)]
        for left in (None, *SEEDS):
            some = [r for r in runs if left is None or r != run_name(side, left)]
            tail = "" if left is None else f"_no{left}"
            out[f"kept5_{side}{tail}"] = [(r, kept[r], 1 / len(some)) for r in some]
            out[f"half5_{side}{tail}"] = [s for r in some for s in equal(r, second[r], 1 / len(some))]
    for seed in SEEDS:
        out[f"cross_s{seed}"] = [(run_name(side, seed), kept[run_name(side, seed)], 0.5) for side in PREFIX]
    return out


# ---------------------------------------------------------------- the average

def average(files: list[tuple[Path, float]]) -> tuple[dict, list[str]]:
    """The checkpoint of the weighted mean of the files' decoders, and each file's sha256. Weights sum to 1."""
    if abs(sum(w for _, w in files) - 1) > 1e-9:
        raise ValueError(f"weights sum to {sum(w for _, w in files)}, not 1")
    total, first, shas = {}, None, []
    for f, w in files:
        ck = torch.load(f, map_location="cpu", weights_only=True)
        shas.append(hashlib.sha256(f.read_bytes()).hexdigest())
        first = first or ck
        if differ := [k for k in SAME if ck[k] != first[k]]:
            raise ValueError(f"{f}: its {', '.join(differ)} is not {files[0][0]}'s")
        if ck["mask_decoder"].keys() != first["mask_decoder"].keys():
            raise ValueError(f"{f}: other weights than {files[0][0]}")
        for k, v in ck["mask_decoder"].items():
            if v.dtype != torch.float32:
                raise ValueError(f"{f}: {k} is {v.dtype}, not a float32 weight")
            total[k] = total.get(k, 0) + w * v.double()
    return {**{k: first[k] for k in SAME}, "mask_decoder": {k: v.float() for k, v in total.items()}}, shas


def make(out: Path) -> None:
    photos = {r: photos_of(r) for r in RUNS}
    if any(p["ids"] != photos[RUNS[0]]["ids"] for p in photos.values()):
        raise SystemExit("the runs' photo results are not of the same photos")
    done = {}
    for name, sources in recipes(photos, validation_halves(photos[RUNS[0]]["ids"])).items():
        ck, shas = average([(epoch_file(r, e), w) for r, e, w in sources])
        atomic_write(out / "decoders" / f"{name}.pt", lambda f, ck=ck: torch.save(ck, f))
        done[name] = [{"run": r, "epoch": e, "weight": w, "sha256": s} for (r, e, w), s in zip(sources, shas)]
        print(f"{name}: {len(sources)} decoders", flush=True)
    (out / "averages.json").write_text(json.dumps(done, indent=1) + "\n")


# ---------------------------------------------------------------- distances

def flat(state: dict) -> np.ndarray:
    return torch.cat([v.double().flatten() for _, v in sorted(state.items())]).numpy()


def distances() -> list[str]:
    def load(f: Path) -> np.ndarray:
        return flat(torch.load(f, map_location="cpu", weights_only=True)["mask_decoder"])
    predictor, _ = build_sam(ft.FtParams.from_config(RunConfig.from_params_yaml()).weights)
    start = {"refined": load(ft.MODEL_DIR / f"{START}.pt"), "fresh": flat(predictor.model.mask_decoder.state_dict())}
    lines, moves, lasts = ["Euclidean distances of the mask decoders' weights",
                           f"  {'run':14s} {'epochs':>6s} {'start-last':>10s} {'20-last':>8s} {'30-last':>8s}"], {}, {}
    for side in PREFIX:
        for seed in SEEDS:
            run = run_name(side, seed)
            last = photos_of(run)["epochs"][-1]["epoch"]
            end = lasts[side, seed] = load(epoch_file(run, last))
            moves[side, seed] = end - start[side]
            since = [f"{np.linalg.norm(end - load(epoch_file(run, e))):8.2f}" if e < last else f"{'-':>8s}" for e in (20, 30)]
            lines.append(f"  {run:14s} {last:6d} {np.linalg.norm(moves[side, seed]):10.2f} {' '.join(since)}")
    for side in PREFIX:
        pairs = list(itertools.combinations(SEEDS, 2))
        cos = [moves[side, a] @ moves[side, b] / np.linalg.norm(moves[side, a]) / np.linalg.norm(moves[side, b])
               for a, b in pairs]
        apart = [np.linalg.norm(lasts[side, a] - lasts[side, b]) for a, b in pairs]
        lines.append(f"  {side}: two runs' moves from their start, cosine {min(cos):.2f} to {max(cos):.2f}; "
                     f"their last decoders {min(apart):.2f} to {max(apart):.2f} apart")
    cross = [np.linalg.norm(lasts["refined", s] - lasts["fresh", s]) for s in SEEDS]
    return [*lines, f"  a seed's refined and fresh last decoders: {min(cross):.2f} to {max(cross):.2f} apart"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "distances"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--to", type=Path, help="distances: also write them here")
    args = ap.parse_args(argv)
    if args.command == "make":
        make(args.out)
        return
    text = "\n".join(distances()) + "\n"
    print(text, end="")
    if args.to:
        args.to.write_text(text)


if __name__ == "__main__":
    main()
