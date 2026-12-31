"""Ticket ML-51 P3: fill ood_eval's cache for one checkpoint, a share of the photos per process.

    python analysis/ml51/ood_cache.py --checkpoint outputs/ml51/fit/s123/model.pt \\
        --config outputs/ml51/fit/s123/config.json --photos outputs/ml51/ood_photos.json --cache outputs/ml51/ood_cache \\
        --share 0 2

`bighome` has the time for the forward passes and no exiftool, which coffeecv.fit_ood_probe needs to leave out photos
in the test split's bursts. So this runs there, through ood_eval.embed_photo itself, and fit_ood_probe and ood_eval
run unchanged on the laptop with --cache-dir on the copied cache. --config is needed for a run directory: without one
the config falls back to params.yaml, whose seed is another split's. --photos is JSON, {"fit": [...], "test": [...]} of
repo paths. Rerun it to resume.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if not (REPO / "coffeecv").is_dir():        # run from a copy outside analysis/: the current directory is the repo
    REPO = Path.cwd()
sys.path.insert(0, str(REPO))

from coffeecv.class_list import load_classes  # noqa: E402
from coffeecv.infer import _sha, inference_tta_for, load_model  # noqa: E402
from coffeecv.ood_eval import Unmeasurable, embed_photo, split_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config")
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["fit", "test"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--share", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    lists = json.loads(a.photos.read_text())
    i, n = a.share
    photos = sorted({p for s in a.sets for p in lists[s]})[i::n][:a.limit]
    cfg, source = split_config(a.checkpoint, a.config)
    model, head = load_model(a.checkpoint, cfg.model_name, len(load_classes(cfg.resolve_paths()[1])))
    sha, tta = _sha(a.checkpoint), inference_tta_for(a.checkpoint, cfg.model_name)
    print(f"{len(photos)} photos, config {source}, seed {cfg.seed}, {cfg.seg_decoder}, tta {tta}", flush=True)
    t0, declined = time.time(), 0
    for k, p in enumerate(photos, 1):
        try:
            embed_photo(REPO / p, cfg, model, head, 40, tta, a.cache, sha)
        except Unmeasurable:
            declined += 1
        if k % 10 == 0 or k == len(photos):
            print(f"{k}/{len(photos)}  {(time.time() - t0) / k:.1f} s a photo, {declined} declined", flush=True)


if __name__ == "__main__":
    main()
