"""ML-47 P3's trial: each side's fine-tune through seg_finetune's own command on the card, 2 epochs on a few photos.

    python -m analysis.ml47.p3_toy --device cuda

Checks the epoch files, the start, the rate and the selection rule in the cards, and the photos' file. Writes to outputs/ml47_toy/; the names end _toy, so no
other run's resume state is touched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace

from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig

PER_ROLE = {"train": 8, "neg_train": 8, "val": 4, "neg_select": 4}
SIDES = {"ml47_refined_toy": (["--init", "models/seg/xl0_v8.pt", "--lr", "2e-5"], 2e-5, "models/seg/xl0_v8.pt"),
         "ml47_fresh_toy": ([], 1e-4, None)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    read, label_rows = RunConfig.from_params_yaml, ft.label_rows

    def few(session: str) -> list[dict]:
        kept = defaultdict(list)
        for r in label_rows(session):
            kept[r["role"]].append(r)
        return [r for role, n in PER_ROLE.items() for r in kept[role][:n]]

    RunConfig.from_params_yaml = staticmethod(lambda: (c := read()) and replace(c, seg_ft={**c.seg_ft, "epochs": 2}))
    ft.label_rows, ft.MODEL_DIR = few, REPO_ROOT / "outputs" / "ml47_toy"
    for name, (extra, lr, init) in SIDES.items():
        ft.main(["train", "--labels", "pass20", "--seed", "42", "--name", name, *extra, "--threads", "8",
                 "--device", args.device])
        card = json.loads((ft.MODEL_DIR / f"{name}.json").read_text())
        got = (card["seg_ft"]["lr"], card["seg_ft"]["select_min_area_frac"], card["seg_ft"]["select_beta"], card["init"] and card["init"]["model"],
               card["label_set"]["roles"], sorted(f.name for f in (ft.EPOCHS_ROOT / name).iterdir()))
        want = (lr, 0.01, 2.0, init, PER_ROLE, ["epoch_01.pt", "epoch_02.pt"])
        if got != want:
            raise SystemExit(f"{name}: {got}, expected {want}")
        photos = json.loads(ft.photos_file(ft.MODEL_DIR / f"{name}.pt").read_text())["epochs"]
        again = [ft.selection_score(e, *want[1:3])["score"] for e in photos]
        if again != [h["score"] for h in card["history"]]:
            raise SystemExit(f"{name}: the photos' file gives {again}, not the card's scores")
        print(f"{name}: as decided; device {card['device']}", flush=True)


if __name__ == "__main__":
    main()
