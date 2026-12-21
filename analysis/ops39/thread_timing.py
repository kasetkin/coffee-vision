"""OPS-39 P5 (D7): how fast the fit embeds on this machine at the thread count OMP_NUM_THREADS sets.

The fit's time is its embedding (exp303: 8,087 s of training views against 92 s of fitting), so this times that and
nothing else: the backbone `fit_frozen_head` builds, its eval transform, the first `--n` patches of seed 123's val
split as `build_fold_datasets` cuts them (real crops, the same ones every run), embedded in the fit's batch size
through the same `bb.features(x)[readout]` call. The patches are built once, untimed; one warm-up batch is not
counted; then the whole set is embedded again and again for at least `--seconds`.

    OMP_NUM_THREADS=8  PYTHONPATH=. python analysis/ops39/thread_timing.py
    OMP_NUM_THREADS=16 PYTHONPATH=. python analysis/ops39/thread_timing.py
    OMP_NUM_THREADS=2  PYTHONPATH=. python analysis/ops39/thread_timing.py --n 32 --seconds 5     # toy scale

Prints one line: threads, ms per image, images timed, and the process's peak RSS (VmHWM). Sets torch's thread count
from OMP_NUM_THREADS and refuses to run when it is unset or torch does not take it, so a line always says what it
measured.
"""
from __future__ import annotations

import argparse
import os
import socket
import time
from pathlib import Path

import torch

from coffeecv.backbones import build_backbone
from coffeecv.fit_frozen_head import EMBED_BATCH, frozen_config
from coffeecv.fold_data import build_fold_datasets
from coffeecv.transforms import build_eval_transform


def peak_rss_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("no VmHWM in /proc/self/status")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=512, help="val patches to embed (default 512, 16 batches)")
    p.add_argument("--seconds", type=float, default=240, help="keep embedding the set for at least this long")
    p.add_argument("--backbone", default="dinov3_vitb16")
    p.add_argument("--readout", default="cls_mean")
    args = p.parse_args()

    want = os.environ.get("OMP_NUM_THREADS")
    if not want:
        raise SystemExit("OMP_NUM_THREADS is unset: set it")
    # torch's default caps at the physical cores and ignores OMP_NUM_THREADS above them (bighome: 16 gives 8),
    # so the count is set here explicitly; the fit does not do this, so 16 there needs a code change.
    torch.set_num_threads(int(want))
    if int(want) != torch.get_num_threads():
        raise SystemExit(f"OMP_NUM_THREADS={want!r} but torch uses {torch.get_num_threads()} threads")

    bb = build_backbone(args.backbone)
    cfg = frozen_config(bb.name, seed=123, smoke=False)
    eval_tf = build_eval_transform(cfg.patch_resize)
    ds = build_fold_datasets(cfg, eval_tf, eval_tf, only=("val",)).val
    n = min(args.n, len(ds))
    x = torch.stack([ds[i][0] for i in range(n)])
    batches = [x[s:s + EMBED_BATCH] for s in range(0, n, EMBED_BATCH)]

    with torch.no_grad():
        bb.features(batches[0])[args.readout]                    # warm-up, not counted
        images, spent = 0, 0.0
        while spent < args.seconds:
            for b in batches:
                t = time.perf_counter()
                bb.features(b)[args.readout].float()
                spent += time.perf_counter() - t
                images += len(b)

    print(f"host={socket.gethostname()} threads={torch.get_num_threads()} ms_per_img={1000 * spent / images:.1f} "
          f"images={images} seconds={spent:.0f} peak_rss_mib={peak_rss_mib():.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
