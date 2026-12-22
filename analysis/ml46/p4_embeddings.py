"""ML-46 P4: do the card and the CPUs give the same embeddings? (D4, D11)

    python -m analysis.ml46.p4_embeddings embed xl0|dino --device cpu|cuda --out outputs/ml46_p4/<name>.npz
    python -m analysis.ml46.p4_embeddings compare A.npz B.npz

xl0: 50 of pass19's training photos (fixed draw), each prepared as serving prepares it. dino: the 1,024 val patches of
gpu_tests/export_patches.py (--patches). Each file also holds its inputs' sha256, so a comparison says whether two
machines prepared the same input. On the laptop, run it with the main checkout's data on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from coffeecv import model_io
from coffeecv import seg_finetune as ft
from coffeecv.backbones import build_backbone
from coffeecv.sam_loader import build_sam

XL0 = "efficientvit_sam/efficientvit_sam_xl0.pt"


def inputs(network: str, patches: Path | None, limit: int | None):
    if network == "dino":
        files = sorted(patches.glob("*.np[yz]"))
        x = np.load(files[0])
        x = (x if isinstance(x, np.ndarray) else x[x.files[0]]).astype(np.float32)[:limit]
        return [x[i:i + 32] for i in range(0, len(x), 32)]
    rows = [r for r in ft.label_rows("pass19") if r["role"] in ft.TRAIN_ROLES]
    pick = np.random.default_rng(46).choice(len(rows), 50, replace=False)[:limit]
    return (model_io.sam_input(ft.load_pair(rows[i])[0], 1024)[0] for i in pick)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed")
    e.add_argument("network", choices=["xl0", "dino"])
    e.add_argument("--device", choices=["cpu", "cuda"], required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--patches", type=Path)
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--limit", type=int)
    c = sub.add_parser("compare")
    c.add_argument("files", type=Path, nargs=2)
    args = ap.parse_args()
    if args.command == "compare":
        a, b = (np.load(f) for f in args.files)
        x, y = (d["emb"].reshape(len(d["emb"]), -1).astype(np.float64) for d in (a, b))
        cos = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
        same = int((a["sha"] == b["sha"]).sum())
        print(f"{args.files[0].name} vs {args.files[1].name}: {len(cos)} embeddings, {same} from the same input bytes; "
              f"lowest cosine 1 - {1 - cos.min():.2e}, median 1 - {1 - np.median(cos):.2e}; largest difference "
              f"{np.abs(x - y).max() / np.abs(x).max():.1e} of the largest value; bar 0.9999998 "
              f"{'met' if cos.min() >= 0.9999998 else 'MISSED'}")
        return
    torch.set_num_threads(args.threads)
    if args.network == "xl0":
        predictor, digest = build_sam(XL0)
        encoder = ft.Encoder(predictor.model, XL0, digest, args.device) if args.device == "cuda" else None

        @torch.no_grad()
        def run(x):
            return (encoder.submit(x)() if encoder else predictor.model.image_encoder(torch.from_numpy(x))).numpy()
    else:
        bb = build_backbone("dinov3_vitb16")
        if args.device == "cuda":
            from coffeecv.card import CardBackbone
            on_card = CardBackbone(bb)

            def run(x):
                return next(on_card.embedded([torch.from_numpy(x)], "cls_mean"))[0]
        else:
            @torch.no_grad()
            def run(x):
                return bb.features(torch.from_numpy(x))["cls_mean"].numpy()
    out, sha, spent = [], [], 0.0
    for x in inputs(args.network, args.patches, args.limit):
        sha.extend(hashlib.sha256(row.tobytes()).hexdigest() for row in x)
        t = time.perf_counter()
        out.append(run(x))
        spent += time.perf_counter() - t
    emb = np.concatenate(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, emb=emb, sha=np.array(sha))
    print(f"{args.network} on {args.device}: {len(emb)} in {spent:.1f} s, {1000 * spent / len(emb):.1f} ms each, "
          f"torch {torch.__version__}, {args.threads} threads -> {args.out}")


if __name__ == "__main__":
    main()
