"""Ticket ML-51 P3: exp310-315's recorded metrics, per seed and per country, with photo counts, with and without Nicaragua.

    python analysis/ml51/seed_metrics.py > analysis/ml51/seed_metrics.txt

Reads each run's archived predictions_<split>.csv. "Without Nicaragua" drops Nicaragua's patches and takes the macro-F1
over the other ten; a patch answered Nicaragua still counts as wrong for its country.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
RUNS = range(310, 316)


def f1s(rows: list[dict], classes: list[str]) -> dict[str, float]:
    out = {}
    for c in classes:
        tp = sum(r["true_label"] == c == r["pred_label"] for r in rows)
        out[c] = 2 * tp / max(1, sum(r["true_label"] == c for r in rows) + sum(r["pred_label"] == c for r in rows))
    return out


def main() -> None:
    for split in ("val", "test"):
        per, photos, all11, ten = {}, {}, [], []
        for x in RUNS:
            [d] = EXPERIMENTS.glob(f"exp{x}__*")
            classes = json.loads((d / "config.json").read_text())["class_ids"]
            rows = list(csv.DictReader((d / f"predictions_{split}.csv").read_text().splitlines()))
            per[x] = f1s(rows, classes)
            photos = {c: len({(r["folder_id"], r["photo"]) for r in rows if r["true_label"] == c}) for c in classes}
            all11.append(np.mean(list(per[x].values())))
            others = [c for c in classes if c != "Nicaragua"]
            ten.append(np.mean(list(f1s([r for r in rows if r["true_label"] != "Nicaragua"], others).values())))
        seeds = [json.loads(next(EXPERIMENTS.glob(f"exp{x}__*/config.json")).read_text())["seed"] for x in RUNS]
        print(f"{split}: patch F1 by country\n{'country':12s} {'photos':>6s} " + " ".join(f"{'s' + str(s):>7s}" for s in seeds))
        for c in photos:
            print(f"{c:12s} {photos[c]:6d} " + " ".join(f"{per[x][c]:7.4f}" for x in RUNS))
        for name, v in (("macro, 11", all11), ("without Nic.", ten)):
            print(f"{name:12s} {'':6s} " + " ".join(f"{a:7.4f}" for a in v) + f"   mean {np.mean(v):.4f}, {min(v):.4f}-{max(v):.4f}")
        print()


if __name__ == "__main__":
    main()
