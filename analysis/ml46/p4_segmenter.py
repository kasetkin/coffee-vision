"""ML-46 P4: the segmenter's fine-tune for 2 epochs, as P6 will run it but for the length (D4).

    python -m analysis.ml46.p4_segmenter --name ml46_cpu_toy
    python -m analysis.ml46.p4_segmenter --name ml46_card_toy --device cuda

seg_finetune's own command on pass19 from xl0_v8 at 2e-5, seed 123, 8 threads, with seg_ft.epochs 2; the model and its
card go to outputs/ml46_p4/, not models/seg/. The name ends _toy, so it touches no other run's resume state.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if not args.name.endswith(ft.TOY_SUFFIX):
        ap.error(f"--name must end {ft.TOY_SUFFIX}")
    read = RunConfig.from_params_yaml
    RunConfig.from_params_yaml = staticmethod(lambda: (c := read()) and replace(c, seg_ft={**c.seg_ft, "epochs": 2}))
    ft.MODEL_DIR = REPO_ROOT / "outputs" / "ml46_p4"
    ft.main(["train", "--labels", "pass19", "--seed", "123", "--name", args.name, "--init", "models/seg/xl0_v8.pt",
             "--lr", "2e-5", "--threads", "8", "--device", args.device])


if __name__ == "__main__":
    main()
