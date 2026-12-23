"""ML-46 P8, on bighome: the iGPU's outputs (p8_run.py) against PyTorch's on the same inputs (p8_inputs.py), and both
against the labels, held to ADR 0020's bars.

    python -m analysis.ml46.p8_compare --dir outputs/ml46_p8 --run outputs/ml46_p7_card/s123 \
        --probe models/dino3b16_segxl0v8_s123.ood_probe.json --json OUT.json

Segmenter: masks in the encoder's frame, as seg_finetune.evaluate scores them. Classifier: the run's own head on both
sets of readouts, per patch, and per photo as serving pools them (the mean of its patches' probabilities). --probe:
a released model's guard, which reads DINOv3's readout alone, so it fits any head here. ADR 0020 holds the cosine on the
photos the guard accepts, and lets no verdict change; the cosine over every patch is reported too. Exits 1 if a bar is
missed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from coffeecv import model_io
from coffeecv import seg_finetune as sf
from coffeecv.config import RunConfig
from coffeecv.infer import PROBE_THRESHOLD, probe_score

BARS = {"least_mask_iou": 0.999, "least_cosine": 0.999, "photo_answers_changed_share": 0.01, "p95_probability_change": 0.05}


def segmenter(d: Path, low: dict[str, np.ndarray]) -> dict:
    p = sf.FtParams.from_config(RunConfig.from_params_yaml())
    rows = {r["id"]: r for r in sf.label_rows("pass20")}
    listed = json.loads((d / "photos" / "photos.json").read_text())["photos"][:len(low["igpu"])]
    score = {b: {"val": [], "neg_select": []} for b in low}
    agree = []
    for i, photo in enumerate(listed):
        _, label = sf.load_pair(rows[photo["id"]])
        lab = torch.from_numpy(sf.label_in_frame(label, 1024))
        valid, mask = lab != sf.IGNORE, {}
        for b in low:
            up = F.interpolate(torch.from_numpy(low[b][i])[None, None], (1024, 1024), mode="bilinear",
                               align_corners=False)[0, 0]
            mask[b] = up[valid] > 0
            bean = photo["role"] == "val"
            score[b][photo["role"]].append(float(sf.hard_iou(mask[b], lab[valid] == 1)) if bean
                                           else float(mask[b].float().mean()) < p.select_min_area_frac)
        agree.append(float(sf.hard_iou(mask["igpu"], mask["torch"])))
    worst = sorted(zip(agree, [x["id"] for x in listed]))[:5]
    return {"photos": len(listed), "least_mask_iou": min(agree), "median_mask_iou": float(np.median(agree)),
            "below_bar": sum(a < BARS["least_mask_iou"] for a in agree), "worst": worst,
            "scores": {b: {"bean_iou": float(np.mean(s["val"])), "negatives_right": int(sum(s["neg_select"])),
                           "negatives": len(s["neg_select"])} for b, s in score.items()}}


def classifier(d: Path, run: Path, probe: dict, reads: dict[str, np.ndarray]) -> dict:
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    ids, w, bias = ck["class_ids"], ck["head"]["weight"].numpy(), ck["head"]["bias"].numpy()
    index = json.loads((d / "patches" / "patches.json").read_text())["patches"]
    a, b = reads["igpu"], reads["torch"]
    cosine = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    probs = {k: model_io.softmax(model_io.head_logits(x, w, bias)) for k, x in reads.items()}
    by_photo: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(index[:len(a)]):
        by_photo.setdefault((p["split"], p["photo"]), []).append(i)
    refused = {k: {n for n, at in by_photo.items() if probe_score(x[at], probe) > PROBE_THRESHOLD}
               for k, x in reads.items()}
    served = [i for n, at in by_photo.items() if n not in refused["torch"] for i in at]
    out = {"least_cosine": float(cosine[served].min()), "least_cosine_every_patch": float(cosine.min()),
           "refused": sorted(n[1] for n in refused["torch"]),
           "verdicts_changed": len(refused["igpu"] ^ refused["torch"]),
           "finite": bool(np.isfinite(a).all()), "splits": {}}
    changes = []
    for split in ("val", "test"):
        at = [i for i, p in enumerate(index) if p["split"] == split]
        true = [r["true_label"] for r in csv.DictReader((run / f"predictions_{split}.csv").open())][:len(at)]
        y, photos = np.array([ids.index(t) for t in true]), np.array([index[i]["photo"] for i in at])
        names, group = np.unique(photos, return_inverse=True)
        first = np.array([np.flatnonzero(group == g)[0] for g in range(len(names))])
        res = {"patches": len(at), "photos": len(names)}
        pooled = {}
        for k in probs:
            pp = probs[k][at]
            pooled[k] = np.stack([pp[group == g].mean(0) for g in range(len(names))])
            res[k] = {"patch_macro_f1": float(f1_score(y, pp.argmax(1), average="macro")),
                      "photo_macro_f1": float(f1_score(y[first], pooled[k].argmax(1), average="macro"))}
        res["patch_answers_changed"] = int((probs["igpu"][at].argmax(1) != probs["torch"][at].argmax(1)).sum())
        res["photo_answers_changed"] = int((pooled["igpu"].argmax(1) != pooled["torch"].argmax(1)).sum())
        changes.append(np.abs(pooled["igpu"] - pooled["torch"]).max(1))
        out["splits"][split] = res
    n = sum(s["photos"] for s in out["splits"].values())
    out["photo_answers_changed_share"] = sum(s["photo_answers_changed"] for s in out["splits"].values()) / n
    out["p95_probability_change"] = float(np.quantile(np.concatenate(changes), 0.95))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    igpu = np.load(args.dir / "out" / "litert.npz")
    low = {"igpu": igpu["low"], "torch": np.load(args.dir / "photos" / "torch.npz")["low"]}
    reads = {"igpu": igpu["readouts"], "torch": np.load(args.dir / "patches" / "torch.npz")["readouts"]}
    if any(len(x["igpu"]) != len(x["torch"]) for x in (low, reads)):
        raise SystemExit("the iGPU's outputs do not cover the inputs")
    res = {"bars": BARS, "segmenter": segmenter(args.dir, low),
           "classifier": classifier(args.dir, args.run, json.loads(args.probe.read_text()), reads)}
    s, c = res["segmenter"], res["classifier"]
    res["passed"] = {"least_mask_iou": s["least_mask_iou"] >= BARS["least_mask_iou"], "finite": c["finite"],
                     "least_cosine": c["least_cosine"] >= BARS["least_cosine"], "verdicts": c["verdicts_changed"] == 0,
                     **{k: c[k] <= BARS[k] for k in ("photo_answers_changed_share", "p95_probability_change")}}
    args.json.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    return 0 if all(res["passed"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
