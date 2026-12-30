"""ML-47 P2: many decoders over the same base weights, each photo encoded once (D6, D11, D12). It chooses nothing.

    python -m analysis.ml47.score_segmenters masks --models xl0_v8 xl0_v9_s42 --sets pool --out outputs/ml47_scores
    python -m analysis.ml47.score_segmenters masks ... --shard 0/2      # one of two processes over the same --out
    python -m analysis.ml47.score_segmenters report --out outputs/ml47_scores --to analysis/ml47/scores.txt

masks: each photo's canonical photo encoded once and decoded by every model at serving's prompt and output
(params.yaml), on the CPU at 4 threads, as the tracked masks and crops were made. Per photo and model: the mask's area
fraction and sha256, and its IoU with the owner's label when there is one. The sets:

    validation   pass20's validation photos            test   test3's
    ml23         ML-23's 12 hard photos (analysis/ml40/ml23_photos.txt)
    pool         every photo the pool's sessions crop, before the exclusions

A photo in several sets is done once. The masks of the test split are also written, <out>/<model>/<id>.png with
seg_predict's index.csv, which `seg_review paired` reads. Run again, it goes on where it stopped; an --out made by
other decoders is refused.

report: per model and set, bean IoU, the bean photos lost and the negatives masked, at params.yaml's
seg_min_area_frac. Lost (D6): the mask is under that share of the photo, so the live site takes the whole frame; or it
is not, but its IoU with the label is under 0.5. Then the two sides seed by seed, each model against xl0_v8 photo by
photo, and every lost or masked photo by name. A model named <run>_eNN is epoch NN of that run, which its card did not
keep (outputs/seg_epochs; D11): scored like the rest, and its side's for that seed only if D21 keeps it (KEPT). For a model that cut the tracked crops, how many masks are the same.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from analysis.ml40.p6_compare import load_ml23, ml23_photos
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.merge_rig import merge_cmd_args
from coffeecv.repo_files import read_csv
from coffeecv.seg_dataset import photo_id
from coffeecv.seg_review import mask_iou
from coffeecv.segment_beans import BeanSegmenter, d4_box, load_decoder, mask_sha256, named_params

SETS = ("validation", "test", "ml23", "pool")
LABELS = {"validation": "pass20", "train": "pass20", "test": "test3"}
BASE = "xl0_v8"
SEEDS = (42, 123, 7, 1, 2)
STOPPED_EARLY = (42, 123)    # seeds of which a run stopped before epoch 40 (D20)
# D21: the epoch that stands for a run whose card kept another, by D8's older score
KEPT = {"xl0_v10r_s42": 25, "xl0_v10r_s123": 13, "xl0_v10_s42": 29, "xl0_v10_s123": 26}
THREADS = 4
WRONG_IOU = 0.5              # D6 (b)
CROPS = REPO_ROOT / "data" / "segcropped"


# ---------------------------------------------------------------- the photos

def label_index() -> dict[str, dict]:
    """{dataset path: its labels.csv row}, of pass20 and test3."""
    return {r["path"]: r for s in sorted(set(LABELS.values()))
            for r in read_csv(REPO_ROOT / "data" / "ml5_labels" / s / "labels.csv")}


def pool_reports() -> list[tuple[str, dict]]:
    """(dataset path, the tracked crop's report entry) of every photo the pool's sessions crop."""
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    _, sessions = merge_cmd_args(stages["merge_segpool"]["cmd"])
    out = []
    for s in sessions:
        for f in sorted((CROPS / s).glob("class_*/segcrop_report.json")):
            out += [(f"dataset/{s}/{f.parent.name}/{e['file']}", e) for e in json.loads(f.read_text())]
    return out


def photo_sets(sets: list[str], labels: dict[str, dict]) -> dict[str, list[str]]:
    """{dataset path: the sets it is in}, in the order of `sets`."""
    members = {"validation": [p for p, r in labels.items() if r["split"] == "validation"],
               "test": [p for p, r in labels.items() if r["split"] == "test"],
               "ml23": [f"dataset/{p}" for p in ml23_photos()] if "ml23" in sets else [],
               "pool": [p for p, _ in pool_reports()] if "pool" in sets else []}
    out: dict[str, list[str]] = {}
    for s in sets:
        for p in members[s]:
            out.setdefault(p, []).append(s)
    return out


def load(path: str) -> np.ndarray:
    return load_ml23(path.removeprefix("dataset/"))      # the stored canonical photo, or one made as serving does


# ---------------------------------------------------------------- masks

class ManyDecoders:
    """One encoder and the mask decoders of several fine-tunes of its weights."""

    def __init__(self, files: dict[str, str]):
        cfg = RunConfig.from_params_yaml()
        if cfg.seg_prompt != "box":
            raise ValueError(f"seg_prompt {cfg.seg_prompt!r}: decode_points draws the box alone")
        self.output = cfg.seg_mask_select
        self.seg = BeanSegmenter(named_params(cfg.seg_ft["weights"], self.output))
        self.decoders, self.sha256 = {}, {}
        for name, f in files.items():
            self.sha256[name] = load_decoder(self.seg.model, f, self.seg.weights_sha256)
            self.decoders[name] = copy.deepcopy(self.seg.model.mask_decoder)

    def masks(self, rgb: np.ndarray) -> dict[str, tuple[np.ndarray, float]]:
        self.seg.encode(rgb)
        out = {}
        for name, decoder in self.decoders.items():
            self.seg.model.mask_decoder = decoder
            out[name] = self.seg.decode_points([], [], self.output)     # no points: predict_mask's own box
        return out


def epoch_of(model: str) -> tuple[str, int] | None:
    """xl0_v10r_s42_e25 -> (xl0_v10r_s42, 25): a saved epoch of a run; None for a finished model."""
    m = re.fullmatch(r"(\w+)_e(\d+)", model)
    return (m[1], int(m[2])) if m else None


def decoder_file(model: str) -> str:
    e = epoch_of(model)
    return f"outputs/seg_epochs/{e[0]}/epoch_{e[1]:02d}.pt" if e else f"models/seg/{model}.pt"


def card_line(model: str, card: dict) -> str:
    e = epoch_of(model)
    c = next(h for h in card["history"] if h["epoch"] == e[1]) if e else card["chosen"]
    return (f"  {model:16s} epoch {c['epoch']:2d} of {len(card['history']) - 1:2d}  IoU {c['val_miou']:.4f}  negatives right "
            f"{c['neg_select_empty']:.4f}  score {c['score']:.4f}  ({card['labels']}{', kept by D21' if e and KEPT.get(e[0]) == e[1] else ', not the epoch kept' if e else ''})")


def run_masks(models: list[str], sets: list[str], out: Path, shard: tuple[int, int], limit: int | None) -> None:
    torch.set_num_threads(THREADS)
    many = ManyDecoders({m: decoder_file(m) for m in models})
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "models.json"
    if meta.exists() and json.loads(meta.read_text()) != many.sha256:
        raise SystemExit(f"{out} holds other decoders' masks ({meta.name}); give another --out")
    meta.write_text(json.dumps(many.sha256, indent=2) + "\n")
    labels = label_index()
    todo = list(photo_sets(sets, labels))[:limit]
    done = {r["path"] for r in rows_of(out)}
    todo = [p for i, p in enumerate(todo) if i % shard[1] == shard[0] and p not in done]
    t0 = time.perf_counter()
    with open(out / f"rows_{shard[0]}of{shard[1]}.jsonl", "a") as f:
        for n, path in enumerate(todo, 1):
            label = labels.get(path)
            truth = (np.array(Image.open(REPO_ROOT / label["mask"])) > 0
                     if label and label["status"] == "accepted" else None)
            row = {"path": path, "models": {}}
            for name, (mask, pred_iou) in many.masks(load(path)).items():
                row["models"][name] = {
                    "area": int(np.count_nonzero(mask)) / mask.size, "mask_sha256": mask_sha256(mask),
                    "iou": None if truth is None else mask_iou(mask, truth), "pred_iou": pred_iou,
                    "size": list(mask.shape), "box": d4_box(mask) if mask.any() else None}
                if label and label["split"] == "test":
                    (out / name).mkdir(exist_ok=True)
                    Image.fromarray(mask).convert("1").save(out / name / f"{photo_id(path)}.png")
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"shard {shard[0]}: {n}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)


def rows_of(out: Path) -> list[dict]:
    """The rows written so far; a last line cut short by a stop is left out, and its photo done again."""
    rows = []
    for f in sorted(out.glob("rows_*.jsonl")):
        text = f.read_text()
        whole = text[:text.rfind("\n") + 1]
        if whole != text:
            f.write_text(whole)
        rows += [json.loads(ln) for ln in whole.splitlines()]
    return rows


def write_indexes(out: Path, rows: dict[str, dict], labels: dict[str, dict], models: list[str]) -> None:
    for m in models:
        index = [{"id": photo_id(p), "source": labels[p]["source"], "split": "test", "path": p,
                  "photo_sha256": labels[p]["photo_sha256"], "mask_sha256": r["models"][m]["mask_sha256"],
                  "height": r["models"][m]["size"][0], "width": r["models"][m]["size"][1],
                  "area_frac": f"{r['models'][m]['area']:.4f}", "pred_iou": f"{r['models'][m]['pred_iou']:.4f}",
                  "box": " ".join(map(str, r["models"][m]["box"] or []))}
                 for p, r in rows.items() if p in labels and labels[p]["split"] == "test"]
        if index:
            with open(out / m / "index.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(index[0]))
                wr.writeheader()
                wr.writerows(index)


# ---------------------------------------------------------------- report

def outcome(r: dict, negative: bool, t: float) -> str:
    """"" for a right answer, or what is wrong with one model's mask of one photo (D6)."""
    small = r["area"] == 0 or r["area"] < t                  # segment_beans.mask_and_crop's fallback
    if negative:
        return "" if small else "masked"
    if small:
        return "no usable mask"
    return "wrong area" if r["iou"] is not None and r["iou"] < WRONG_IOU else ""


def side_of(model: str) -> tuple[str, int] | None:
    """(side, seed) of the decoder that stands for a run: the epoch D21 keeps, else the finished model."""
    run, epoch = epoch_of(model) or (model, None)
    if KEPT.get(run) != epoch:
        return None
    m = re.fullmatch(r"xl0_v10(r?)_s(\d+)", run)
    return (("refined" if m[1] else "fresh"), int(m[2])) if m else None


def report(out: Path) -> str:
    t = RunConfig.from_params_yaml().seg_min_area_frac
    models = list(json.loads((out / "models.json").read_text()))
    rows = {r["path"]: r for r in rows_of(out)}
    labels = label_index()
    status = {p: r["status"] for p, r in labels.items()}
    write_indexes(out, rows, labels, models)
    L = ["ML-47: segmenters over the same frozen encoder, measured by analysis/ml47/score_segmenters.py. Nothing chosen.",
         f"A mask under {t} of the photo is no usable mask; a mask over a wrong area has an IoU under {WRONG_IOU}."]
    stats: dict[tuple[str, str], dict[str, float]] = {}
    bad: dict[str, list[tuple[str, str, str, float]]] = {m: [] for m in models}
    for s in SETS:
        want = [p for p, r in photo_sets([s], labels).items()]
        got = [p for p in want if p in rows]
        if not got:
            continue
        pos = [p for p in got if status.get(p, "accepted") == "accepted"]
        neg = [p for p in got if status.get(p) == "negative"]
        labelled = [p for p in pos if p in labels]
        L += ["", f"== {s}: {len(got)} of {len(want)} photos: {len(pos)} with beans ({len(labelled)} labelled), "
                  f"{len(neg)} negatives, {len(got) - len(pos) - len(neg)} dropped by the owner, not scored ==",
              f"  {'model':16s} {'mean IoU':>8s} {'median':>7s} {'<0.9':>5s} {'no mask':>8s} {'wrong area':>11s} {'neg masked':>11s}"]
        for m in models:
            what = {p: outcome(rows[p]["models"][m], p in neg, t) for p in (*pos, *neg)}
            bad[m] += [(s, w, p, rows[p]["models"][m]["area"]) for p, w in what.items() if w]
            ious = [rows[p]["models"][m]["iou"] for p in labelled]
            n = {w: sum(v == w for v in what.values()) for w in ("no usable mask", "wrong area", "masked")}
            stats[m, s] = {"IoU": float(np.mean(ious)) if ious else float("nan"),
                           "lost": n["no usable mask"] + n["wrong area"], "masked": n["masked"]}
            L.append(f"  {m:16s} " + (f"{np.mean(ious):8.4f} {np.median(ious):7.4f} {sum(i < 0.9 for i in ious):5d}"
                                     if ious else f"{'-':>8s} {'-':>7s} {'-':>5s}")
                     + f" {n['no usable mask']:8d} {n['wrong area']:11d} {n['masked']:11d}")
        if BASE in models and labelled:
            for m in models:
                if m != BASE:
                    d = [rows[p]["models"][m]["iou"] - rows[p]["models"][BASE]["iou"] for p in labelled]
                    L.append(f"  {m} against {BASE}, per photo: mean {np.mean(d):+.4f}; better by over 0.05: "
                             f"{sum(x > 0.05 for x in d)}, worse: {sum(x < -0.05 for x in d)}")

    L += ["", "== The cards: the epoch kept, on the validation photos, by each card's own rule (cards from before ML-47 D17 score otherwise) =="]
    for m in models:
        run = (epoch_of(m) or (m,))[0]
        L.append(card_line(m, json.loads((REPO_ROOT / "models" / "seg" / f"{run}.json").read_text())))

    sides = {side_of(m): m for m in models if side_of(m)}
    pairs = [(sides["refined", x], sides["fresh", x], x) for x in SEEDS
             if ("refined", x) in sides and ("fresh", x) in sides]
    if pairs:
        L += ["", "== The two sides by seed: refined minus fresh; * a run of the pair stopped early =="]
        for s in SETS:
            for key in ("IoU", "lost", "masked"):
                if (pairs[0][0], s) not in stats or np.isnan(stats[pairs[0][0], s]["IoU"]) and key == "IoU":
                    continue
                d = [stats[a, s][key] - stats[b, s][key] for a, b, _ in pairs]
                f = "+.4f" if key == "IoU" else "+.0f"
                L.append(f"  {s:10s} {key:6s} " + "  ".join(f"s{x}{'*' if x in STOPPED_EARLY else ''} {v:{f}}" for (_, _, x), v in zip(pairs, d))
                         + f"   mean {np.mean(d):+.4f}, range {min(d):{f}} to {max(d):{f}}")

    tracked = dict(pool_reports())
    crops = json.loads(next(CROPS.glob("*/segcrop_manifest.json")).read_text())["segmenter"]["decoder_sha256"]
    for m, sha in json.loads((out / "models.json").read_text()).items():
        both = [p for p in rows if p in tracked]
        if sha == crops and both:
            same = sum(rows[p]["models"][m]["mask_sha256"] == tracked[p]["mask_sha256"] for p in both)
            L += ["", f"{m} cut the tracked crops: {same} of {len(both)} masks are the same, bit for bit."]

    L += ["", "== Every photo lost or masked: the mask's share of the photo =="]
    for m in models:
        L.append(f"  {m}")
        L += [f"    {s:10s} {w:14s} {a:.4f}  {p.removeprefix('dataset/')}" for s, w, p, a in bad[m]]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("masks", "report"))
    ap.add_argument("--models", nargs="+", help="names in models/seg/, or <run>_eNN for a saved epoch")
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th photo from the i-th")
    ap.add_argument("--limit", type=int, help="the first N photos, a trial")
    ap.add_argument("--to", type=Path, help="report: also write it here")
    args = ap.parse_args()
    if args.what == "masks":
        if not args.models:
            ap.error("masks needs --models")
        i, n = map(int, args.shard.split("/"))
        run_masks(args.models, args.sets, args.out.resolve(), (i, n), args.limit)
        return
    text = report(args.out.resolve())
    print(text, end="")
    if args.to:
        args.to.write_text(text)


if __name__ == "__main__":
    main()
