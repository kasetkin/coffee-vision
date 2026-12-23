"""ML-46 P7: the models trained with the card, run whole on the CPU: do they score what the card's run recorded?

    python -m analysis.ml46.p7_cpu_check seg xl0_v9_s42 --labels pass20 --out outputs/ml46_p7/cpu_seg.json
    python -m analysis.ml46.p7_cpu_check head outputs/ml46_card/s123 --out outputs/ml46_p7/cpu_head.json

seg     the validation photos encoded on the CPU, decoded by the saved decoder: bean IoU, negatives, score, beside
        the chosen epoch's in the model's card.
head    the run's validation and test patches rebuilt, embedded on the CPU and answered by the saved head: macro-F1
        beside metrics.json's, and against predictions_*.csv the answers that change and the largest probability gap.

It reports; the bars are the reader's. --limit N: N photos of each kind (seg) or N patches (head), a trial run.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from coffeecv import seg_finetune as sf
from coffeecv.backbones import build_backbone
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.dino_classifier import load_frozen_checkpoint
from coffeecv.fit_frozen_head import embed
from coffeecv.fold_data import build_fold_datasets
from coffeecv.linear_head import cross_entropy, predict
from coffeecv.metrics import compute_split_metrics
from coffeecv.sam_loader import build_sam
from coffeecv.transforms import build_eval_transform


def seg(name: str, labels: str, limit: int | None) -> dict:
    cfg = RunConfig.from_params_yaml()
    p = sf.FtParams.from_config(cfg)
    predictor, wsha = build_sam(p.weights)
    path = sf.MODEL_DIR / f"{name}.pt"
    sf.load_init(predictor.model, path, wsha, cfg)
    predictor.model.mask_decoder.eval()
    rows = sf.label_rows(labels)
    if limit is not None:
        rows = [r for role in sf.SELECT_ROLES for r in [x for x in rows if x["role"] == role][:limit]]
    encoder = sf.Encoder(predictor.model, p.weights, wsha)
    sel = sf.Selection(rows, encoder)
    cpu = sf.evaluate(predictor.model, sel, sf.output_index(cfg.seg_mask_select), p.select_min_area_frac)
    recorded = json.loads(path.with_suffix(".json").read_text())["chosen"]
    return {"model": name, "photos": [len(sel.val), len(sel.neg)], "cpu": cpu, "recorded": recorded,
            "difference": {k: cpu[k] - recorded[k] for k in cpu}}


def head(run: Path, limit: int | None) -> dict:
    config, metrics = (json.loads((run / f"{n}.json").read_text()) for n in ("config", "metrics"))
    known = {f.name for f in fields(RunConfig)}
    cfg = RunConfig(**{k: tuple(v) if k == "train_capture_dirs" else v for k, v in config.items() if k in known})
    ids, readout = config["class_ids"], config["dino"]["readout"]
    bb = build_backbone(config["dino"]["backbone"])
    model = load_frozen_checkpoint(run / "model.pt", bb.name, len(ids))
    tf = build_eval_transform(cfg.patch_resize)
    out = {"run": str(run), "recorded_device": config["dino"]["device"].get("device"), "splits": {}}
    for split in ("val", "test"):
        fold = build_fold_datasets(cfg, tf, tf, only=(split,))
        ds = getattr(fold, split)
        rows = list(csv.DictReader((run / f"predictions_{split}.csv").open()))
        if [m.photo_name for m in ds.meta] != [r["photo"] for r in rows]:
            raise SystemExit(f"{split}: the rebuilt patches are not the recorded ones")
        if limit is not None:
            ds, rows = Subset(ds, range(min(limit, len(ds)))), rows[:limit]
        X, y, _ = embed(ds, bb, readout)
        pred, probs, _ = predict(model.head, X)
        then = np.array([[float(r[f"p_{k}"]) for k in ids] for r in rows])
        gap = np.abs(probs - then).max(axis=1)
        f1 = compute_split_metrics(y, pred, cross_entropy(probs, y), ids, fold.class_labels)["macro_f1"]
        out["splits"][split] = {
            "patches": len(rows), "cpu_macro_f1": f1, "recorded_macro_f1": metrics["splits"][split]["macro_f1"],
            "answers_changed": sum(ids[p] != r["pred_label"] for p, r in zip(pred, rows, strict=True)),
            "largest_probability_gap": float(gap.max()), "p95_probability_gap": float(np.quantile(gap, 0.95))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["seg", "head"])
    ap.add_argument("model", help="seg: the model's name; head: the run's directory")
    ap.add_argument("--labels", default="pass20")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = seg(args.model, args.labels, args.limit) if args.what == "seg" else head(REPO_ROOT / args.model, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
