"""ML-46 P8, on bighome: what the iGPU check reads, and PyTorch's own outputs on the same inputs (CPU, fp32).

    python -m analysis.ml46.p8_inputs photos --decoder models/seg/xl0_v9_s42.pt --out outputs/ml46_p8/photos
    python -m analysis.ml46.p8_inputs patches --run outputs/ml46_p7_card/s123 --out outputs/ml46_p8/patches

photos    photos.json, the segmenter's validation photos by id, role and the md5 their canonical photo has in the DVC
          store (yappy holds that store, so they are copied there and not sent), and torch.npz, output 3's low logits.
patches   patches.bin and patches.json, the run's validation and test patches as lossless JPEG XL, back to back; and
          torch.npz, their readouts. --limit: a trial run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import imagecodecs
import numpy as np
import torch

from coffeecv import seg_finetune as sf
from coffeecv.backbones import build_backbone
from coffeecv.canonical import canonical_path
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.fit_frozen_head import embed
from coffeecv.fold_data import build_fold_datasets
from coffeecv.repo_files import sha256_file
from coffeecv.segment_beans import BeanSegmenter, SegParams
from coffeecv.transforms import build_eval_transform


def photos(decoder: str, out: Path, limit: int | None) -> None:
    cfg = RunConfig.from_params_yaml()
    seg = BeanSegmenter(SegParams(mask_select=cfg.seg_mask_select, prompt=cfg.seg_prompt, weights=cfg.seg_weights,
                                  decoder=decoder, decoder_sha256=sha256_file(REPO_ROOT / decoder)))
    k = sf.output_index(cfg.seg_mask_select)
    rows = [r for role in sf.SELECT_ROLES for r in [x for x in sf.label_rows("pass20") if x["role"] == role][:limit]]
    listed, low = [], []
    for r in rows:
        path = canonical_path(REPO_ROOT / r["path"])
        rgb, _ = sf.load_pair(r)
        seg._encode(rgb)
        low.append(seg._decode(*rgb.shape[:2], multimask=True)[0][k - 1])
        listed.append({"id": r["id"], "role": r["role"], "md5": hashlib.md5(path.read_bytes()).hexdigest()})
    (out / "photos.json").write_text(json.dumps({"decoder_sha256": sha256_file(REPO_ROOT / decoder), "output": k,
                                                 "photos": listed}, indent=1) + "\n")
    np.savez(out / "torch.npz", low=np.stack(low).astype(np.float32))
    print(f"{len(listed)} photos", flush=True)


def patches(run: Path, out: Path, limit: int | None) -> None:
    config = json.loads((run / "config.json").read_text())
    known = {f.name for f in fields(RunConfig)}
    cfg = RunConfig(**{k: tuple(v) if k == "train_capture_dirs" else v for k, v in config.items() if k in known})
    bb, tf = build_backbone(config["dino"]["backbone"]), build_eval_transform(cfg.patch_resize)
    index, features = [], []
    with (out / "patches.bin").open("wb") as f:
        for split in ("val", "test"):
            ds = getattr(build_fold_datasets(cfg, tf, tf, only=(split,)), split)
            n = len(ds) if limit is None else min(limit, len(ds))
            for i in range(n):
                data = imagecodecs.jpegxl_encode(np.asarray(ds.patches[i]), lossless=True, effort=5)
                f.write(data)
                index.append({"split": split, "photo": ds.meta[i].photo_name, "bytes": len(data)})
            features.append(embed(torch.utils.data.Subset(ds, range(n)), bb, config["dino"]["readout"])[0])
    (out / "patches.json").write_text(json.dumps({"resize": cfg.patch_resize, "patches": index}) + "\n")
    np.savez(out / "torch.npz", readouts=np.concatenate(features).astype(np.float32))
    print(f"{len(index)} patches, {sum(p['bytes'] for p in index) / 1e6:.0f} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["photos", "patches"])
    ap.add_argument("--decoder")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "photos":
        photos(args.decoder, args.out, args.limit)
    else:
        patches(args.run, args.out, args.limit)


if __name__ == "__main__":
    main()
