"""ML-40 P6 (D6, D7): the three XL0-v8 candidates against xl0_v7r_s123, measured; nothing is chosen here.

    python analysis/ml40/p6_compare.py ml23      # ML-23's photos through each segmenter -> p6_ml23_areas.json
    python analysis/ml40/p6_compare.py report    # p6_threshold.txt and p6_compare.txt

`ml23` runs each segmenter (the serving box prompt, params.yaml seg_mask_select, 4 threads as seg_predict) on the
photos of analysis/ml40/ml23_photos.txt and records each mask's area fraction. `report` reads the stored masks of the
test split (seg_ml19_predict@xl0_v7r_s123, seg_ml40_predict@<candidate>) and test1's labels (the owner's, D11) and
writes:

  p6_threshold.txt  D7: seg_min_area_frac = half the smallest area fraction among test1's accepted positive labels
                    (dropped photos not counted), to six decimals, with the photo it comes from.
  p6_compare.txt    per model: the validation score (the cards': the candidates' chosen epoch; xl0_v7r_s123's is the
                    candidates' epoch 0, the init scored on the same pass18 validation set); test mIoU and median IoU
                    against test1's labels, overall and by source; at 0.028521 and at D7's value, the test positives
                    whose mask is empty or tiny (under the threshold: serving's D18 fallback) and the test negatives
                    whose mask is empty or tiny (no crop) or not; ML-23's photos masked or not. Then each candidate
                    against xl0_v7r_s123 photo by photo (paired IoU change, photo bootstrap), and the best candidate by
                    D6's validation score, with the count of test positives whose two masks differ (IoU below 0.95)
                    for the owner's paired pages (D6 (c)).

A mask's IoU does not depend on the threshold; the threshold decides only whether serving crops to it.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coffeecv.config import REPO_ROOT, RunConfig  # noqa: E402
from coffeecv.repo_files import read_csv  # noqa: E402
from coffeecv.seg_review import mask_iou  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD = 0.028521                                   # params.yaml's since XL0-v6 (ML-13), kept by ML-16 D9
CANDIDATES = ("xl0_v8_s42", "xl0_v8_s123", "xl0_v8_s7")
BASE = "xl0_v7r_s123"
MODELS = (BASE, *CANDIDATES)
MASKS = {BASE: REPO_ROOT / "data" / "seg_masks_ml19" / BASE,
         **{c: REPO_ROOT / "data" / "seg_masks_ml40" / c for c in CANDIDATES}}
LABELS = REPO_ROOT / "data" / "ml5_labels" / "test1" / "labels.csv"
ML23_LIST = HERE / "ml23_photos.txt"
ML23_AREAS = HERE / "p6_ml23_areas.json"
SOURCES = ("pool", "segmenter_positive", "internet_positive")
DIFFER = 0.95                                    # D6 (c): the paired pages show masks that differ below this IoU
BOOT, SEED = 4000, 20261202


def decoder(model: str) -> str:
    return f"models/seg/{model}.pt"


def segmenter_name(model: str) -> str:
    """The name segment_beans.named_params takes: a named segmenter, or WEIGHTS:DECODER for a candidate."""
    return model if model == BASE else f"{RunConfig.from_params_yaml().seg_ft['weights']}:{decoder(model)}"


# ---------------------------------------------------------------- ml23

def ml23_photos() -> list[str]:
    return [ln.strip() for ln in ML23_LIST.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def load_ml23(path: str) -> np.ndarray:
    """A photo under dataset/ as the models read it: its stored canonical photo, or one made from the original as
    serving makes an upload's (the Vietnam example has none stored)."""
    from coffeecv import canonical as cn
    stored = cn.canonical_path(REPO_ROOT / "dataset" / path)
    data = stored.read_bytes() if stored.is_file() else cn.canonicalize_file(REPO_ROOT / "dataset" / path)
    return cn.load_canonical(data)


def run_ml23() -> None:
    import torch
    from coffeecv.segment_beans import BeanSegmenter, named_params
    torch.set_num_threads(4)                     # seg_predict's, so a test photo's mask is the stored one's
    select = RunConfig.from_params_yaml().seg_mask_select
    photos = ml23_photos()
    rgbs = {p: load_ml23(p) for p in photos}
    out = {"threads": 4, "mask_select": select, "photos": photos, "area_frac": {}}
    for model in MODELS:
        seg = BeanSegmenter(named_params(segmenter_name(model), select))
        out["area_frac"][model] = {p: float(seg.predict_mask(rgbs[p]).mean()) for p in photos}
        print(model, {Path(p).name: round(a, 5) for p, a in out["area_frac"][model].items()}, flush=True)
    ML23_AREAS.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {ML23_AREAS.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------- report

def threshold(labels: list[dict]) -> dict:
    """D7: half the smallest area fraction among the accepted positive labels, to six decimals."""
    sized = []
    for r in labels:
        if r["status"] == "accepted":
            m = np.array(Image.open(REPO_ROOT / r["mask"])) > 0
            sized.append((float(m.mean()), r["path"]))
    smallest = min(sized)
    return {"value": round(0.5 * smallest[0], 6), "smallest": smallest[0], "photo": smallest[1], "n": len(sized),
            "under": sorted((a, p) for a, p in sized if a < round(0.5 * smallest[0], 6))}


def model_masks(model: str) -> dict[str, dict]:
    """{photo_sha256: index row with the mask's path} of a model's stored test masks."""
    d = MASKS[model]
    return {r["photo_sha256"]: {**r, "file": d / f"{r['id']}.png"} for r in read_csv(d / "index.csv")}


def measure(model: str, labels: list[dict]) -> dict:
    """Per test photo of test1: the model's area fraction, and for an accepted positive its IoU with the label."""
    index = model_masks(model)
    missing = [r["path"] for r in labels if r["photo_sha256"] not in index]
    if missing:
        raise SystemExit(f"{model}: no stored mask of {len(missing)} test photos, e.g. {missing[0]}")

    def one(r: dict) -> tuple[str, dict]:
        row = index[r["photo_sha256"]]
        out = {"source": r["source"], "status": r["status"], "area": float(row["area_frac"])}
        if r["status"] == "accepted":
            pred = np.array(Image.open(row["file"])) > 0
            out["iou"] = mask_iou(pred, np.array(Image.open(REPO_ROOT / r["mask"])) > 0)
        return r["path"], out

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, labels))


def card_scores(model: str) -> dict:
    """The validation score D6 (a) reads: a candidate's chosen epoch; the init's (xl0_v7r_s123's) epoch 0 of a
    candidate's history, scored on the same pass18 validation set (the same in every candidate)."""
    if model == BASE:
        zeros = [json.loads((REPO_ROOT / f"models/seg/{c}.json").read_text())["history"][0] for c in CANDIDATES]
        if len({json.dumps(z, sort_keys=True) for z in zeros}) != 1:
            raise SystemExit("the candidates' epoch 0 differ: the init is not scored alike")
        own = json.loads((REPO_ROOT / f"models/seg/{BASE}.json").read_text())["chosen"]
        return {**zeros[0], "epoch": "init (epoch 0)", "own_card": own}
    return json.loads((REPO_ROOT / f"models/seg/{model}.json").read_text())["chosen"]


def fmt_rate(n: int, d: int) -> str:
    return f"{n}/{d}"


def bootstrap(deltas: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    means = deltas[rng.integers(0, len(deltas), (BOOT, len(deltas)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def report() -> None:
    labels = read_csv(LABELS)
    if any(r["split"] != "test" for r in labels):
        raise SystemExit("test1 holds a photo outside the test split")
    th = threshold(labels)
    new = th["value"]
    t_lines = [
        "ML-40 P6, D7: seg_min_area_frac re-derived from test1's labels (the owner's, D11): half the smallest area",
        "fraction (label pixels / photo pixels) among the accepted test-positive labels, dropped photos not counted.",
        "",
        f"accepted positive labels: {th['n']}",
        f"smallest: {th['smallest']:.6f}  {th['photo']}",
        f"seg_min_area_frac = round(0.5 * {th['smallest']:.6f}, 6) = {new:.6f}   (today 0.028521)",
        f"accepted labels under it: {len(th['under'])}",
    ]
    (HERE / "p6_threshold.txt").write_text("\n".join(t_lines) + "\n")

    m = {model: measure(model, labels) for model in MODELS}
    cards = {model: card_scores(model) for model in MODELS}
    ml23 = json.loads(ML23_AREAS.read_text()) if ML23_AREAS.exists() else None
    pos = [r["path"] for r in labels if r["status"] == "accepted"]
    dropped = [r["path"] for r in labels if r["status"] == "dropped"]
    neg = [r["path"] for r in labels if r["status"] == "negative"]
    L = ["ML-40 P6 (D6, D7): the XL0-v8 candidates against xl0_v7r_s123. Measured, nothing chosen.",
         f"Test split: {len(pos)} positives with an accepted test1 label ({', '.join(f'{s} {sum(m[BASE][p]['source'] == s for p in pos)}' for s in SOURCES)}),"
         f" {len(dropped)} dropped by the owner (not scored), {len(neg)} negatives.",
         f"Thresholds: today's {OLD} and D7's {new:.6f} (analysis/ml40/p6_threshold.txt). A mask's IoU does not",
         "depend on them; under the threshold serving takes the whole photo (D18 fallback) instead of the crop.",
         "", "== Validation (the cards, pass18's validation set: 206 positives, 88 negatives) =="]
    L.append(f"  {'model':13s} {'epoch':>15s} {'val mIoU':>9s} {'neg empty':>10s} {'score':>7s}")
    for model in MODELS:
        c = cards[model]
        L.append(f"  {model:13s} {str(c['epoch']):>15s} {c['val_miou']:9.4f} {c['neg_select_empty']:10.3f} "
                 f"{c['score']:7.4f}")
    own = cards[BASE]["own_card"]
    L.append(f"  ({BASE}'s own card, on pass17's validation set: epoch {own['epoch']}, val mIoU "
             f"{own['val_miou']:.4f}, neg empty {own['neg_select_empty']:.3f}, score {own['score']:.4f})")

    L += ["", "== Test positives against test1's labels: IoU =="]
    L.append(f"  {'model':13s} {'group':20s} {'n':>4s} {'mIoU':>7s} {'median':>7s} {'min':>7s} {'<0.9':>5s} {'<0.5':>5s}")
    for model in MODELS:
        for group in ("all", *SOURCES):
            ious = [m[model][p]["iou"] for p in pos if group == "all" or m[model][p]["source"] == group]
            if not ious:
                continue
            L.append(f"  {model:13s} {group:20s} {len(ious):4d} {np.mean(ious):7.4f} {statistics.median(ious):7.4f} "
                     f"{min(ious):7.4f} {sum(i < 0.9 for i in ious):5d} {sum(i < 0.5 for i in ious):5d}")

    for t in (OLD, new):
        L += ["", f"== At seg_min_area_frac {t:.6f} =="]
        L.append(f"  {'model':13s} {'pos empty':>10s} {'pos tiny':>9s} {'neg empty':>10s} {'neg tiny':>9s} "
                 f"{'neg masked':>11s}" + (f" {'ML-23 masked':>13s}" if ml23 else ""))
        for model in MODELS:
            a = m[model]
            pe = sum(a[p]["area"] == 0 for p in pos)
            pt = sum(0 < a[p]["area"] < t for p in pos)
            ne = sum(a[p]["area"] == 0 for p in neg)
            nt = sum(0 < a[p]["area"] < t for p in neg)
            nm = len(neg) - ne - nt
            row = (f"  {model:13s} {fmt_rate(pe, len(pos)):>10s} {fmt_rate(pt, len(pos)):>9s} "
                   f"{fmt_rate(ne, len(neg)):>10s} {fmt_rate(nt, len(neg)):>9s} {fmt_rate(nm, len(neg)):>11s}")
            if ml23:
                ar = ml23["area_frac"][model]
                row += f" {fmt_rate(sum(v >= t for v in ar.values()), len(ar)):>13s}"
            L.append(row)
        for model in MODELS:
            a = m[model]
            bad = [(a[p]["area"], p) for p in pos if a[p]["area"] < t]
            if bad:
                L.append(f"  {model}: test positives empty or tiny: " +
                         "; ".join(f"{Path(p).name} {ar:.4f}" for ar, p in sorted(bad)))
            masked = [(a[p]["area"], p) for p in neg if a[p]["area"] >= t]
            if masked:
                L.append(f"  {model}: test negatives masked: " +
                         "; ".join(f"{Path(p).name} {ar:.4f}" for ar, p in sorted(masked, reverse=True)))

    if ml23:
        L += ["", f"== ML-23's photos (analysis/ml40/ml23_photos.txt): mask area fraction; * under {new:.6f}, "
                  f"+ under {OLD} =="]
        L.append("  " + f"{'photo':48s}" + "".join(f"{model:>14s}" for model in MODELS))
        for p in ml23["photos"]:
            cells = []
            for model in MODELS:
                v = ml23["area_frac"][model][p]
                cells.append(f"{v:.4f}{'*' if v < new else ('+' if v < OLD else ' ')}")
            L.append("  " + f"{Path(p).parent.name[:14] + '/' + Path(p).name:48.48s}" + "".join(f"{c:>14s}" for c in cells))

    L += ["", f"== Each candidate against {BASE}, paired by test positive (IoU change, photo bootstrap 95%) =="]
    for c in CANDIDATES:
        d = np.array([m[c][p]["iou"] - m[BASE][p]["iou"] for p in pos])
        lo, hi = bootstrap(d)
        better = sum(x > 0.05 for x in d)
        worse = sum(x < -0.05 for x in d)
        L.append(f"  {c:13s} mean {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  median {np.median(d):+.4f}  "
                 f"better by >0.05: {better}  worse by >0.05: {worse}")
        for p in sorted(pos, key=lambda q: m[c][q]["iou"] - m[BASE][q]["iou"])[:3]:
            L.append(f"      worst: {Path(p).name} {m[BASE][p]['iou']:.4f} -> {m[c][p]['iou']:.4f}")
    changes = [float(np.mean([m[c][p]["iou"] - m[BASE][p]["iou"] for p in pos])) for c in CANDIDATES]
    mious = [float(np.mean([m[c][p]["iou"] for p in pos])) for c in CANDIDATES]
    scores = [cards[c]["score"] for c in CANDIDATES]
    L.append(f"  the v8 recipe over its {len(CANDIDATES)} seeds: validation score {min(scores):.4f}-{max(scores):.4f}, "
             f"test mIoU {min(mious):.4f}-{max(mious):.4f}, paired change {min(changes):+.4f} to {max(changes):+.4f}")

    best = max(CANDIDATES, key=lambda c: cards[c]["score"])
    idx_b, idx_c = model_masks(BASE), model_masks(best)
    differ = []
    for r in labels:
        if r["status"] == "negative":
            continue
        a, b = idx_b[r["photo_sha256"]], idx_c[r["photo_sha256"]]
        if a["mask_sha256"] == b["mask_sha256"]:
            continue
        iou = mask_iou(np.array(Image.open(a["file"])) > 0, np.array(Image.open(b["file"])) > 0)
        if iou < DIFFER:
            differ.append((iou, r["path"], r["status"]))
    L += ["", "== D6 (c) =="]
    L.append(f"  best candidate by D6's validation score: {best} ({cards[best]['score']:.4f}; "
             + ", ".join(f"{c} {cards[c]['score']:.4f}" for c in CANDIDATES if c != best) + ")")
    L.append(f"  test positives whose {best} and {BASE} masks differ, IoU below {DIFFER}: {len(differ)} "
             f"({sum(s == 'dropped' for _, _, s in differ)} of them dropped in test1, shown without a label)")
    for iou, p, s in sorted(differ):
        L.append(f"    {iou:.4f}  {p}" + ("  (no label: dropped)" if s == "dropped" else ""))
    L.append(f"  the pages: python -m coffeecv.seg_review paired --session ml40_d6 --masks "
             f"data/seg_masks_ml19/{BASE} data/seg_masks_ml40/{best} --labels test1 --below {DIFFER}")
    (HERE / "p6_compare.txt").write_text("\n".join(L) + "\n")
    print("\n".join(t_lines + [""] + L))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ml23", "report"))
    args = ap.parse_args(argv)
    run_ml23() if args.what == "ml23" else report()


if __name__ == "__main__":
    main()
