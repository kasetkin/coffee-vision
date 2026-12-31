"""Ticket ML-51 P3 (D9, D13): exp316, fitted without ML-50's 59 photos, on them, beside the live head of the time (exp302)
and the shipped one (exp311, which trained on most of them, so its column is not a test).

    python analysis/ml51/exp316_on_ml50.py [--embeddings outputs/ml51/embeddings]

Reads oob_average.py's embeddings and exp302's answers in live_head_ml50_photos.csv; writes exp316_ml50_photos.csv. A
photo is right when the raw top class is its country, before Nicaragua is withheld, as in P1.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oob_average as oob  # noqa: E402
from coffeecv import crop_io  # noqa: E402


def head_of(run_dir: Path, class_ids: list[str]) -> dict[str, np.ndarray]:
    import torch
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    if (ck["class_ids"], ck["readout"]) != (class_ids, oob.READOUT):
        raise SystemExit(f"{run_dir}/model.pt: another class list or readout")
    return {k: v.double().numpy() for k, v in ck["head"].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=oob.REPO / "outputs/ml51/embeddings")
    a = ap.parse_args()
    shipped = oob.Run.read(311)
    ids, trained = shipped.config["class_ids"], shipped.trained()
    head, feats = head_of(oob.REPO / "outputs/ml51/fit_no_ml50/s123", ids), oob.Features(a.embeddings)
    rows, shoots = [], defaultdict(list)
    for r in csv.DictReader((HERE / "live_head_ml50_photos.csv").read_text().splitlines()):
        p = Path(r["photo"])
        folder = p.parent.name.split("__")[0].removeprefix("class_")
        key = f"{folder}/{crop_io.crop_name(p.stem)}"
        probs = oob.photo_probs(head, feats[key])
        rows.append({"photo": r["photo"], "true": r["true"], "exp302": r["top"], "exp316": ids[int(probs.argmax())],
                     "share": f"{probs.max():.4f}", "true_share": f"{probs[ids.index(r['true'])]:.4f}",
                     "exp311_trained_on_it": key in trained})
        shoots[(r["true"], p.parent.name, p.name[:8])].append(rows[-1])
    with open(HERE / "exp316_ml50_photos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'country':11s} {'folder':34s} {'day':9s} {'photos':>6s} {'exp302':>6s} {'exp316':>6s}  exp316's wrong answers")
    for (c, folder, day), rs in [*sorted(shoots.items()), (("all", "", ""), rows)]:
        wrong = Counter(r["exp316"] for r in rs if r["exp316"] != r["true"])
        print(f"{c:11s} {folder:34s} {day:9s} {len(rs):6d} {sum(r['exp302'] == r['true'] for r in rs):6d} "
              f"{sum(r['exp316'] == r['true'] for r in rs):6d}  " + ", ".join(f"{k} {n}" for k, n in wrong.most_common()))


if __name__ == "__main__":
    main()
