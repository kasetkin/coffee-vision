"""ML-46 P7: a scratch pool cut by a segmenter candidate (D21): every pool session re-cropped by the segcrop stage's
own code, on the CPU as the stage does, then merged and excluded as merge_segpool does. params.yaml, the tracked
crops and dvc.lock are not touched; the candidate replaces params.yaml's decoder in a copy under --out.

    python -m analysis.ml46.p7_pool --decoder models/seg/xl0_v9_s42.pt --out outputs/ml46_p7/xl0_v9_s42
    python -m coffeecv.fit_frozen_head --pool outputs/ml46_p7/xl0_v9_s42/pool --label xl0v9s42 ...

The pool must hold the tracked pool's photos, no more and no fewer, so that both draw one split; its
merge_manifest.json names the segmenter (ML-43 D12). --limit-per-class: a trial run, which skips that check.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
import yaml

from coffeecv.config import REPO_ROOT
from coffeecv.merge_rig import CROP_SUFFIX, merge_cmd_args, merge_rig, read_exclusions
from coffeecv.repo_files import sha256_file
from coffeecv.segcrop_session import segcrop_session

TRACKED = REPO_ROOT / "data" / "segcropped" / "pool"
EXCLUDE = REPO_ROOT / "labels" / "ml3" / "pool_exclude.csv"
THREADS = 4                # the segcrop stages' own: it changes mask bits
WORKERS = 2                # sessions at once: bighome has 8 cores


def crop_session(session: str, out: Path, limit: int | None) -> dict:
    torch.set_num_threads(THREADS)
    return segcrop_session(session, out, limit, root=out)


def photos(pool: Path) -> set[str]:
    return {p.relative_to(pool).as_posix() for p in pool.glob(f"*/*{CROP_SUFFIX}")}


def build(decoder: str, out: Path, limit: int | None = None) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out}: not empty; delete it first")
    params = yaml.safe_load((REPO_ROOT / "params.yaml").read_text())
    params |= {"seg_decoder": decoder, "seg_decoder_sha256": sha256_file(REPO_ROOT / decoder)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    _, sessions = merge_cmd_args(stages["merge_segpool"]["cmd"])
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for job in [pool.submit(crop_session, s, out, limit) for s in sessions]:
            job.result()
    segmenters = [json.loads((out / s / "segcrop_manifest.json").read_text())["segmenter"] for s in sessions]
    if any(x != segmenters[0] for x in segmenters) or segmenters[0]["decoder"] != decoder:
        raise SystemExit(f"the sessions' crops do not all name {decoder}")
    exclude = read_exclusions(EXCLUDE)
    if limit is not None:
        exclude = {(s, c, f) for s, c, f in exclude if (out / s / c / f"{Path(f).stem}{CROP_SUFFIX}").is_file()}
    manifest = merge_rig("pool", sessions, out, exclude)
    got, want = photos(out / "pool"), photos(TRACKED)
    if (got - want) or (limit is None and got != want):
        raise SystemExit(f"not the tracked pool's photos: {len(got - want)} extra, {len(want - got)} missing")
    manifest["segmenter"] = segmenters[0]          # last: a pool that failed a check names none, and no fit takes it
    (out / "pool" / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out / 'pool'}: {len(got)} photos, cut by {decoder}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoder", required=True, help="repo-relative, models/seg/<name>.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-per-class", type=int)
    args = ap.parse_args()
    build(args.decoder, args.out.resolve(), args.limit_per_class)


if __name__ == "__main__":
    main()
