"""ML-47 D16: which epoch each run keeps at other thresholds and betas, from its photos' file. No decoder, no photo.

    python -m analysis.ml47.rescore_epochs xl0_v10r_s42 xl0_v10_s42 --thresholds 0 0.01 0.01745 --betas 1 2

By seg_finetune.selection_score, the training's own; the first best epoch wins, as in training. "lead" is the score's
over the second-best epoch. Validation only: the test split chooses no rule.
"""
from __future__ import annotations

import argparse
import json

from coffeecv.seg_finetune import MODEL_DIR, photos_file, selection_score


def table(name: str, epochs: list[dict], thresholds: list[float], betas: list[float]) -> list[str]:
    n = len(epochs[0]["neg_area"])
    lines = [f"{name}: {len(epochs[0]['val_area'])} positives, {n} negatives, epochs 0-{epochs[-1]['epoch']}",
             f"  {'threshold':>9s} {'beta':>5s} {'epoch':>5s} {'score':>7s} {'lead':>7s} {'IoU':>7s} {'no mask':>7s} {'neg masked':>10s}"]
    for t in thresholds:
        for b in betas:
            scored = [selection_score(e, t, b) for e in epochs]
            k = max(range(len(scored)), key=lambda i: scored[i]["score"])
            s = scored[k]
            lead = s["score"] - max((x["score"] for i, x in enumerate(scored) if i != k), default=float("nan"))
            lines.append(f"  {t:9.5f} {b:5.2f} {epochs[k]['epoch']:5d} {s['score']:7.4f} {lead:7.4f} {s['val_miou']:7.4f} "
                         f"{s['val_no_mask']:7d} {sum(a > t for a in epochs[k]['neg_area']):10d}")
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--thresholds", type=float, nargs="+", required=True, help="a mask over at most this share is none")
    ap.add_argument("--betas", type=float, nargs="+", required=True)
    args = ap.parse_args(argv)
    for name in args.models:
        photos = json.loads(photos_file(MODEL_DIR / f"{name}.pt").read_text())
        print("\n".join(table(name, photos["epochs"], args.thresholds, args.betas)))


if __name__ == "__main__":
    main()
