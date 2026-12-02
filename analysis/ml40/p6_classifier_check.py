"""ML-40 P6, D3 (c): the live classifier, unchanged, on the best candidate's crops at D7's threshold against
xl0_v7r_s123's crops of the same photos. Research only: the crops are written under tmp/ml40_crops/, never into the
pool, and nothing is refitted.

    python analysis/ml40/p6_classifier_check.py pools --model xl0_v8_s42 --threshold 0.017450 [--check 20]
    python analysis/ml40/p6_classifier_check.py measure --model xl0_v8_s42
    python analysis/ml40/p6_classifier_check.py ood --model xl0_v8_s42 --threshold 0.017450
    python analysis/ml40/p6_classifier_check.py report --model xl0_v8_s42 --threshold 0.017450

The classifier is the run the live head comes from: exp292-294 (seeds 42, 123, 7; exp293 is the live
dino3b16_segxl0v7r_country_aug8_ml37lin_s123), each seed's head (outputs/frozen_head/s<seed>/model.pt, checked
against the run's archived predictions) on its own seed's validation and test photos. Those splits are of the pool it
was fitted on, merge_segpool's output at a19d4c8 (8accb443...dir), not today's: ML-38 added photos on 2026-11-29, and
the seeded split of a class moves when its photo count does.

  pools    tmp/ml40_crops/xl0_v7r_s123/pool: that pool, linked from the DVC cache. tmp/ml40_crops/<model>/pool: the
           same files, but every validation and test photo of the three seeds re-cropped from its canonical photo
           by segcrop_session's own functions with <model>'s decoder at --threshold, 4 threads as the stage (a D18
           fallback writes no mask). --check N first re-crops N of those photos with today's segmenter (xl0_v7r_s123
           at 0.028521) and requires them equal to the pool's, so the candidate's crops differ by the segmenter only.
  measure  per seed and pool: the seed's validation and test patches drawn as fit_frozen_head draws them
           (build_fold_datasets, the pool's split at that seed), embedded by DINOv3 at 6 threads (the run's), and
           the seed's head applied (linear_head.predict). The xl0_v7r_s123 arm must reproduce the run's
           predictions_<split>.csv. Predictions to tmp/ml40_p6/cls/<arm>/s<seed>/.
  ood      coffeecv.ood_eval with each segmenter (the live card's training_config, its segmenter and threshold
           replaced for the candidate; the pool above, so "trained on" is exp293's own training split), its own
           cache; reports to tmp/ml40_p6/ood_<arm>.json.
  report   analysis/ml40/p6_classifier_check.txt: per split, patch macro-F1 and photo top-1 (the mean of a photo's
           patch probabilities, as serving averages them) and per-class F1, as ranges over the three seeds, paired by
           photo; the photos whose answer changes; the paired macro-F1 change with a photo bootstrap; the OOD probe's
           catches and refusals on the segmenter test split with each segmenter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coffeecv.config import REPO_ROOT, RunConfig  # noqa: E402

BASE = "xl0_v7r_s123"
BASE_POOL = "8accb443df1c0194751a4245d5848a76.dir"      # merge_segpool's out at a19d4c8: exp292-294's pool
CACHE = REPO_ROOT / ".dvc" / "cache" / "files" / "md5"
CROPS = REPO_ROOT / "tmp" / "ml40_crops"
SCRATCH = REPO_ROOT / "tmp" / "ml40_p6"
EXPS = {42: 292, 123: 293, 7: 294}
SPLITS = ("val", "test")
LIVE = REPO_ROOT / "models" / "dino3b16_segxl0v7r_country_aug8_ml37lin_s123.pt"
OUT = Path(__file__).with_name("p6_classifier_check.txt")
BOOT, BOOT_SEED = 4000, 20261202
OLD = 0.028521


def exp_dir(seed: int) -> Path:
    [d] = (REPO_ROOT / "experiments").glob(f"exp{EXPS[seed]}__*")
    return d


def pool_dir(arm: str) -> Path:
    return CROPS / arm / "pool"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- pools

def base_manifest() -> list[dict]:
    return json.loads((CACHE / BASE_POOL[:2] / BASE_POOL[2:]).read_text())


def eval_photos() -> dict[str, set[int]]:
    """{crop file name: the seeds whose validation or test split holds it}, from the run's archived predictions."""
    out: dict[str, set[int]] = defaultdict(set)
    for seed in EXPS:
        for split in SPLITS:
            with open(exp_dir(seed) / f"predictions_{split}.csv") as f:
                for r in csv.DictReader(f):
                    out[r["photo"]].add(seed)
    return out


def link_base() -> None:
    root = pool_dir(BASE)
    n = 0
    for e in base_manifest():
        dst = root / e["relpath"]
        if dst.is_symlink() or dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(CACHE / e["md5"][:2] / e["md5"][2:], dst)
        n += 1
    print(f"{root.relative_to(REPO_ROOT)}: {len(base_manifest())} files ({n} linked now)")


def segmenter(model: str | None, threshold: float):
    """The serving segmenter (params.yaml's, as segcrop_session builds it), with `model`'s decoder and `threshold`."""
    import torch
    from coffeecv.segment_beans import BeanSegmenter, seg_params
    torch.set_num_threads(4)                              # the segcrop stages' pinned count: it changes mask bits
    p = seg_params(RunConfig.from_params_yaml())
    if model is not None:
        dec = REPO_ROOT / "models" / "seg" / f"{model}.pt"
        p = replace(p, decoder=dec.relative_to(REPO_ROOT).as_posix(), decoder_sha256=sha256(dec))
    return BeanSegmenter(replace(p, min_area_frac=threshold))


def crop_one(seg, name: str, index: dict, out_dir: Path) -> dict:
    """One pool photo re-cropped from its canonical photo into out_dir (segcrop_session's crop_photo and
    write_crop), and its report entry."""
    from coffeecv import canonical as cn
    from coffeecv import crop_io
    from coffeecv.segcrop_session import crop_photo, write_crop
    stem = name[:-len("__cropped.jxl")]
    canonical = cn.canonical_path(index[stem])
    crop = crop_photo(canonical, seg)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / crop_io.crop_name(stem)
    for f in (out, crop_io.mask_path(out)):
        if f.is_symlink() or f.exists():
            f.unlink()
    write_crop(crop, out)
    return {"photo": name, **{k: crop.info[k] for k in ("mask_area_frac", "fallback", "box", "mask_sha256")}}


def check_recrop(n: int, photos: list[tuple[str, str]], index: dict) -> None:
    """N photos re-cropped with today's segmenter equal the pool's crop and mask, decoded."""
    from coffeecv import crop_io
    from PIL import Image
    seg = segmenter(None, OLD)
    tmp = CROPS / "_check"
    bad = []
    for rel, name in photos[:n]:
        crop_one(seg, name, index, tmp / Path(rel).parent)
        mine, theirs = tmp / rel, pool_dir(BASE) / rel
        same = np.array_equal(crop_io.load_crop(mine), crop_io.load_crop(theirs))
        mm, tm = crop_io.mask_path(mine), crop_io.mask_path(theirs)
        same &= mm.exists() == tm.exists() and (not mm.exists() or
                                                np.array_equal(np.array(Image.open(mm)), np.array(Image.open(tm))))
        if not same:
            bad.append(rel)
    print(f"check: {n - len(bad)} of {n} re-crops with today's segmenter equal the pool's")
    (CROPS / "recrop_check.json").write_text(json.dumps({"checked": [rel for rel, _ in photos[:n]],
                                                         "differ": bad}, indent=1) + "\n")
    if bad:
        raise SystemExit(f"re-crops differ from the pool's: {bad[:5]}; the candidate's crops would differ by more "
                         "than the segmenter")


def build_pools(model: str, threshold: float, check: int) -> None:
    from coffeecv.ood_eval import raw_photo_index
    link_base()
    wanted = eval_photos()
    files = {Path(e["relpath"]).name: e["relpath"] for e in base_manifest()}
    missing = sorted(set(wanted) - set(files))
    if missing:
        raise SystemExit(f"{len(missing)} evaluated photos are not in the base pool, e.g. {missing[0]}")
    photos = sorted((files[name], name) for name in wanted)
    index = raw_photo_index()
    if check:
        check_recrop(check, photos, index)
    root = pool_dir(model)
    for e in base_manifest():                              # every file of the base pool, linked
        dst = root / e["relpath"]
        if not (dst.is_symlink() or dst.exists()):
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(CACHE / e["md5"][:2] / e["md5"][2:], dst)
    report_path = CROPS / model / "recrop.json"
    done = {r["photo"]: r for r in json.loads(report_path.read_text())["photos"]} if report_path.exists() else {}
    if done and json.loads(report_path.read_text())["threshold"] != threshold:
        raise SystemExit(f"{report_path} was made at another threshold: delete {CROPS / model} to start over")
    seg = segmenter(model, threshold)
    t0 = time.perf_counter()
    todo = [(rel, name) for rel, name in photos if name not in done]
    for k, (rel, name) in enumerate(todo, 1):
        done[name] = crop_one(seg, name, index, root / Path(rel).parent)
        if k % 25 == 0 or k == len(todo):
            report_path.write_text(json.dumps({"model": model, "threshold": threshold,
                                               "decoder_sha256": seg.decoder_sha256, "threads": 4,
                                               "photos": list(done.values())}, indent=1) + "\n")
            print(f"  {k}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)
    fb = sum(r["fallback"] for r in done.values())
    print(f"{root.relative_to(REPO_ROOT)}: {len(done)} photos re-cropped with {model} at {threshold}, {fb} fallbacks")


# ---------------------------------------------------------------- measure

def head(seed: int):
    import torch
    from torch import nn
    ck = torch.load(REPO_ROOT / "outputs" / "frozen_head" / f"s{seed}" / "model.pt", map_location="cpu",
                    weights_only=True)
    w = ck["head"]["weight"]
    lin = nn.Linear(w.shape[1], w.shape[0])
    lin.load_state_dict(ck["head"])
    return lin, ck


def measure(model: str, arms: tuple[str, ...] | None = None) -> None:
    import torch
    from coffeecv.backbones import build_backbone
    from coffeecv.fit_frozen_head import embed, frozen_config
    from coffeecv.fold_data import build_fold_datasets
    from coffeecv.linear_head import predict
    from coffeecv.metrics import write_predictions_csv
    from coffeecv.transforms import build_eval_transform
    torch.set_num_threads(6)                               # the run's (config.json dino.torch_threads)
    bb = build_backbone("dinov3_vitb16")
    for arm in arms or (BASE, model):
        for seed in EXPS:
            out = SCRATCH / "cls" / arm / f"s{seed}"
            if all((out / f"predictions_{s}.csv").exists() for s in SPLITS):
                continue
            cfg = frozen_config("dinov3_vitb16", seed, False, str(pool_dir(arm).relative_to(REPO_ROOT)))
            tf = build_eval_transform(cfg.patch_resize)
            lin, ck = head(seed)
            for split in SPLITS:
                t = time.perf_counter()
                fold = build_fold_datasets(cfg, tf, tf, only=(split,))
                ds = getattr(fold, split)
                X, y, ms = embed(ds, bb, ck["readout"])
                pred, probs, _ = predict(lin, X)
                out.mkdir(parents=True, exist_ok=True)
                write_predictions_csv(out / f"predictions_{split}.csv", y, pred, fold.class_ids, list(ds.meta), probs)
                print(f"{arm} s{seed} {split}: {len(ds)} patches, {ms:.0f} ms/patch, "
                      f"{time.perf_counter() - t:.0f} s", flush=True)
            if arm == BASE:
                for split in SPLITS:
                    same = reproduces(out / f"predictions_{split}.csv", exp_dir(seed) / f"predictions_{split}.csv")
                    print(f"  {BASE} s{seed} {split}: the run's predictions reproduced: {same}")
                    if not same:
                        raise SystemExit("the base arm does not reproduce the run: the measurement is not the run's")


def read_preds(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def reproduces(mine: Path, theirs: Path, tol: float = 1e-4) -> bool:
    """The same patches (photo, label, answer) and probabilities within `tol`: the run's thread count and code
    give its features to float rounding."""
    a, b = read_preds(mine), read_preds(theirs)
    if len(a) != len(b):
        return False
    keys = [k for k in a[0] if k.startswith("p_")]
    for r, s in zip(a, b):
        if (r["photo"], r["true_label"], r["pred_label"]) != (s["photo"], s["true_label"], s["pred_label"]):
            return False
        if max(abs(float(r[k]) - float(s[k])) for k in keys) > tol:
            return False
    return True


# ---------------------------------------------------------------- ood

def ood(model: str, threshold: float) -> None:
    card = json.loads(LIVE.with_suffix(".json").read_text())
    for arm in (BASE, model):
        cfg = dict(card["training_config"])
        cfg["train_capture_dirs"] = [str(pool_dir(BASE).relative_to(REPO_ROOT))]   # exp293's own split
        if arm != BASE:
            dec = REPO_ROOT / "models" / "seg" / f"{arm}.pt"
            cfg.update(seg_decoder=dec.relative_to(REPO_ROOT).as_posix(), seg_decoder_sha256=sha256(dec),
                       seg_min_area_frac=threshold)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        path = SCRATCH / f"ood_config_{arm}.json"
        path.write_text(json.dumps(cfg, indent=1) + "\n")
        out = SCRATCH / f"ood_{arm}.json"
        if out.exists():
            continue
        subprocess.run([sys.executable, "-m", "coffeecv.ood_eval", "--checkpoint", str(LIVE), "--config", str(path),
                        "--cache-dir", str(SCRATCH / "ood_cache"), "--out", str(out)], check=True, cwd=REPO_ROOT)


# ---------------------------------------------------------------- report

def f1s(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    tp = np.bincount(y[y == p], minlength=k)
    sup, pred = np.bincount(y, minlength=k), np.bincount(p, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sup + pred > 0, 2 * tp / (sup + pred), 0.0)


def arrays(rows: list[dict], classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(true class, patch probabilities, photo index per patch, photo names) of a predictions file."""
    ci = {c: i for i, c in enumerate(classes)}
    photos = sorted({r["photo"] for r in rows})
    pi = {p: i for i, p in enumerate(photos)}
    y = np.array([ci[r["true_label"]] for r in rows])
    P = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    return y, P, np.array([pi[r["photo"]] for r in rows]), photos


def photo_level(y: np.ndarray, P: np.ndarray, ph: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(true class, answered class) per photo: the mean of its patches' probabilities."""
    mean = np.zeros((n, P.shape[1]))
    np.add.at(mean, ph, P)
    yt = np.zeros(n, int)
    yt[ph] = y
    return yt, mean.argmax(axis=1)


def report(model: str, threshold: float) -> None:
    classes = None
    L = [f"ML-40 P6, D3 (c): the live classifier on {model}'s crops at {threshold} against {BASE}'s at {OLD}.",
         "exp292-294's heads (seeds 42/123/7; exp293 is the live head), each on its own seed's validation and test",
         "photos of the pool it was fitted on (a19d4c8); only those photos re-cropped, in tmp/ml40_crops/, never in the",
         "pool. Patches drawn as the run draws them; photo answer = the mean of its patch probabilities.", ""]
    recrop = json.loads((CROPS / model / "recrop.json").read_text())
    L.append(f"re-cropped: {len(recrop['photos'])} photos, {sum(r['fallback'] for r in recrop['photos'])} D18 "
             f"fallbacks with {model} at {threshold}")
    check = json.loads((CROPS / "recrop_check.json").read_text())
    n = len(check["checked"])
    L.append(f"re-crop check: {n - len(check['differ'])} of {n} photos re-cropped with today's code and {BASE} equal "
             "the rebuilt pool's crop and mask")
    same = [reproduces(SCRATCH / "cls" / BASE / f"s{seed}" / f"predictions_{split}.csv",
                       exp_dir(seed) / f"predictions_{split}.csv") for seed in EXPS for split in SPLITS]
    L.append(f"base arm: {sum(same)} of {len(same)} seed/split prediction files reproduce exp292-294's (tol 1e-4)")
    status = subprocess.run(["dvc", "status", "merge_segpool"], cwd=REPO_ROOT, capture_output=True, text=True)
    L.append(f"the pool's stage, dvc status merge_segpool: {status.stdout.strip() or status.stderr.strip()}")
    L.append("Seeds here are the head recipe's three runs (exp292-294), each with its own split and patch draw, so a")
    L.append("range over seeds holds head, split and draw variance together, not three draws of the live head alone.")
    by_split = {s: defaultdict(dict) for s in SPLITS}
    for split in SPLITS:
        for seed in EXPS:
            for arm in (BASE, model):
                rows = read_preds(SCRATCH / "cls" / arm / f"s{seed}" / f"predictions_{split}.csv")
                classes = classes or [k[2:] for k in rows[0] if k.startswith("p_")]
                by_split[split][seed][arm] = arrays(rows, classes)
    k = len(classes)
    for split in SPLITS:
        L += ["", f"== {split} =="]
        macro = {arm: [] for arm in (BASE, model)}
        top1 = {arm: [] for arm in (BASE, model)}
        per_class = {arm: [] for arm in (BASE, model)}
        deltas, changed = [], []
        for seed in EXPS:
            res = {}
            for arm in (BASE, model):
                y, P, ph, photos = by_split[split][seed][arm]
                p = P.argmax(axis=1)
                f = f1s(y, p, k)
                yt, ya = photo_level(y, P, ph, len(photos))
                macro[arm].append(f.mean())
                per_class[arm].append(f)
                top1[arm].append((yt == ya).mean())
                res[arm] = (y, p, ph, photos, yt, ya)
            yb, pb, phb, photos_b, ytb, yab = res[BASE]
            ym, pm, phm, photos_m, ytm, yam = res[model]
            if photos_b != photos_m or not np.array_equal(ytb, ytm):
                raise SystemExit(f"s{seed} {split}: the two arms hold different photos")
            for i in np.flatnonzero(yab != yam):
                changed.append((seed, photos_b[i], classes[ytb[i]], classes[yab[i]], classes[yam[i]]))
            # photo bootstrap of the paired macro-F1 change, photos resampled within class (ML-37's)
            rng = np.random.default_rng([BOOT_SEED, seed])
            by_class = [np.flatnonzero(ytb == c) for c in range(k)]
            boot = []
            for _ in range(BOOT):
                pick = np.concatenate([rng.choice(ix, len(ix)) for ix in by_class if len(ix)])
                w = np.bincount(pick, minlength=len(photos_b))
                sel_b, sel_m = np.repeat(np.arange(len(yb)), w[phb]), np.repeat(np.arange(len(ym)), w[phm])
                boot.append(f1s(ym[sel_m], pm[sel_m], k).mean() - f1s(yb[sel_b], pb[sel_b], k).mean())
            deltas.append((seed, macro[model][-1] - macro[BASE][-1], np.array(boot)))
        L.append("  patch macro-F1 per seed (42, 123, 7) and range:")
        for arm in (BASE, model):
            v = macro[arm]
            L.append(f"    {arm:13s} " + " ".join(f"{x:.4f}" for x in v) + f"   range {min(v):.4f}-{max(v):.4f}")
        L.append("  photo top-1 per seed and range:")
        for arm in (BASE, model):
            v = top1[arm]
            L.append(f"    {arm:13s} " + " ".join(f"{x:.4f}" for x in v) + f"   range {min(v):.4f}-{max(v):.4f}")
        mean_d = np.mean([d for _, d, _ in deltas])
        boot_mean = np.mean([b for _, _, b in deltas], axis=0)
        lo, hi = np.quantile(boot_mean, [0.025, 0.975])
        L.append("  paired macro-F1 change per seed: " + ", ".join(f"s{s} {d:+.4f}" for s, d, _ in deltas) +
                 f"; mean {mean_d:+.4f}, photo bootstrap 95% [{lo:+.4f}, {hi:+.4f}]")
        L.append("  per-class F1, min-max over the seeds, and the mean paired change:")
        for c in range(k):
            b = [f[c] for f in per_class[BASE]]
            m = [f[c] for f in per_class[model]]
            L.append(f"    {classes[c]:11s} {min(b):.3f}-{max(b):.3f}  {min(m):.3f}-{max(m):.3f}  "
                     f"{np.mean(np.array(m) - np.array(b)):+.4f}")
        L.append(f"  photos whose answer changes: {len(changed)}")
        for seed, photo, truth, a, b in changed:
            L.append(f"    s{seed} {photo}: true {truth}, {BASE} {a} -> {model} {b}")
    L += ["", "== The OOD probe on the segmenter test split (coffeecv.ood_eval, the live checkpoint) =="]
    for arm in (BASE, model):
        f = SCRATCH / f"ood_{arm}.json"
        if not f.exists():
            L.append(f"  {arm}: not run")
            continue
        from coffeecv.ood_eval import format_report
        L.append(f"  {arm}:")
        L += ["  " + ln for ln in format_report(json.loads(f.read_text())).splitlines()]
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("pools", "measure", "ood", "report"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--arms", nargs="+", help="measure: only these arms (default: both)")
    args = ap.parse_args(argv)
    if args.what in ("pools", "ood", "report") and args.threshold is None:
        ap.error(f"{args.what} needs --threshold")
    {"pools": lambda: build_pools(args.model, args.threshold, args.check), "measure": lambda: measure(args.model, tuple(args.arms) if args.arms else None),
     "ood": lambda: ood(args.model, args.threshold), "report": lambda: report(args.model, args.threshold)}[args.what]()


if __name__ == "__main__":
    main()
