"""Export real DINOv3 inputs for gpu_tests/dinov3_bench.py: patches of real crops, already through the eval transform.

Runs in the main project's environment (it builds patches through coffeecv), once; the arrays then travel to any GPU's
test environment, which needs no coffeecv. The patches are seed 123's val split as `fold_data.build_fold_datasets`
cuts it for the frozen-head fit, in its order, through the fit's eval transform (`model_io.eval_patch` at
patch_resize): the same set OPS-39 P5 timed (analysis/ops39/thread_timing.py, its first 512), so the bench's CPU
numbers can be checked against that measurement. Never the test split. Written under outputs/ (gitignored), never
committed: inputs.npy (float32 [N, 3, 224, 224], ImageNet-normalised, as the backbone takes them), labels.npy (the
class index), and manifest.json (classes, each patch's photo name, so the bench can split by photo, and the source).

    python -m gpu_tests.export_patches --n 1024
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coffeecv.config import REPO_ROOT
from coffeecv.fit_frozen_head import frozen_config
from coffeecv.fold_data import build_fold_datasets
from coffeecv.transforms import build_eval_transform

SEED = 123                                   # OPS-39 P5's timing set


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=1024, help="patches to export, the val split's first (default 1024)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "gpu_tests" / "dino_patches")
    args = ap.parse_args(argv)

    cfg = frozen_config("dinov3_vitb16", seed=SEED, smoke=False)
    eval_tf = build_eval_transform(cfg.patch_resize)
    ds = build_fold_datasets(cfg, eval_tf, eval_tf, only=("val",)).val
    n = min(args.n, len(ds))
    x = np.empty((n, 3, cfg.patch_resize, cfg.patch_resize), np.float32)
    y = np.empty(n, np.int64)
    for i in range(n):
        t, label = ds[i]
        x[i] = t.numpy() if isinstance(t, torch.Tensor) else t
        y[i] = label
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "inputs.npy", x)
    np.save(args.out / "labels.npy", y)
    manifest = {"source": f"build_fold_datasets val split, seed {SEED}, first {n} of {len(ds)}, eval transform at "
                          f"{cfg.patch_resize}", "patch_resize": cfg.patch_resize, "n": n,
                "classes": list(ds.classes.keys), "photos": [m.photo_name for m in ds.meta[:n]]}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {n} patches ({x.nbytes / 2 ** 20:.0f} MiB), {len(set(manifest['photos']))} photos, "
          f"{len(set(y.tolist()))} classes to {args.out}")


if __name__ == "__main__":
    main()
