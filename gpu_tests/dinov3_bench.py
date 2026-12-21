"""Can this device run the frozen-head fit's DINOv3 ViT-B/16, or train it, and how fast? A test-only benchmark
(gpu_tests/README.md).

Standalone like xl0_bench.py, whose timing helpers it shares: nothing from coffeecv, Python >= 3.10, torch >= 1.10,
and timm with DINOv3 (1.0.30, the main project's pin; on an old torch, from a side folder on PYTHONPATH). The backbone
is built as coffeecv/backbones.py builds it: timm's vit_base_patch16_dinov3 with no classifier, token pooling, the
checkpoint through timm's filter after checking its qkv biases are zero, and the checkpoint's own RoPE periods copied
over timm's recompute. The readout is the fit's, cls_mean: the CLS token beside the patch tokens' mean, 1,536 floats.

The data is real: --patches, gpu_tests/export_patches.py's folder, val patches already through the fit's eval
transform (float32 at 224). Every pass is float32.

Modes (--modes, comma-separated):

    embed  the frozen backbone under no_grad, as the fit embeds (fit_frozen_head.embed, batch 32 there), at each
           --embed-batches size over the first --embed-images patches: ms per image, peak memory
    head   the fit end to end at the device: every patch embedded at batch 32, then a linear head fitted on the CPU
           (multinomial logistic regression, L2 at C=0.1 as linear_head fits it, standardised features, L-BFGS),
           training on half the photos and scoring the other half. The embeddings go to --emb-out, for --compare
    ft     training the backbone itself, which the project does not do (ADR 0006): a linear head on cls_mean with
           cross-entropy and AdamW, and the last 2 blocks, or all of them, trainable, at each --ft-batches size:
           seconds per image and peak memory, or {"oom": true}

    python gpu_tests/dinov3_bench.py --patches outputs/gpu_tests/dino_patches --device cuda --out .../dino_cuda.json
    python gpu_tests/dinov3_bench.py --compare emb/dino_modern8.npy emb/dino_cuda.npy --out .../dino_compare.json

--compare takes embedding files from head runs and reports, against the first, each row's cosine similarity and the
largest difference relative to the first's largest value: how far the device and the torch move the features.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from gpu_tests.xl0_bench import Bench, environment, guarded
except ImportError:                                   # run as a script from gpu_tests/
    from xl0_bench import Bench, environment, guarded

REPO = Path(__file__).resolve().parents[1]
TIMM_NAME = "vit_base_patch16_dinov3"
WEIGHTS = REPO / "models_pretrained" / "dinov3" / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
WEIGHTS_SHA256 = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"   # models_pretrained/manifest.json
FIT_BATCH = 32                                        # fit_frozen_head.EMBED_BATCH
HEAD_C = 0.1                                          # fit_frozen_head's fixed C (ML-1 D3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_dinov3(weights: Path, expect_sha256: str | None):
    import timm
    from timm.models.eva import checkpoint_filter_fn

    if expect_sha256 and sha256(weights) != expect_sha256:
        sys.exit(f"{weights}: sha256 does not match {expect_sha256[:16]}...")
    try:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
    except TypeError:                                 # torch < 1.13 has no weights_only
        sd = torch.load(weights, map_location="cpu")
    nonzero = [k for k, v in sd.items() if k.endswith("qkv.bias") and v.any()]
    if nonzero:
        sys.exit(f"non-zero qkv biases in the checkpoint ({nonzero[:2]}): the no-bias timm variant would drop them")
    model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=0, global_pool="token")
    with contextlib.redirect_stdout(io.StringIO()):
        converted = checkpoint_filter_fn(dict(sd), model)
    model.load_state_dict(converted, strict=True)
    if model.rope.feat_shape is not None:
        sys.exit(f"timm {timm.__version__} caches a RoPE table: copying the checkpoint's periods would not take effect")
    with torch.no_grad():
        model.rope.periods.copy_(sd["rope_embed.periods"].float())
    return model.eval()


def cls_mean(model, x: torch.Tensor) -> torch.Tensor:
    tokens = model.forward_features(x)                # [B, 1 + 4 registers + N, D], final norm applied
    return torch.cat([tokens[:, 0], tokens[:, model.num_prefix_tokens:].mean(dim=1)], dim=1)


# ---------------------------------------------------------------- modes

@torch.no_grad()
def embed_all(model, bench: Bench, x: np.ndarray, batch: int) -> tuple[np.ndarray, float]:
    """Embeddings of every row of x at `batch`, and the seconds spent in the backbone (transfer included)."""
    out, spent = [], 0.0
    for s in range(0, len(x), batch):
        t = bench.now()
        f = cls_mean(model, torch.from_numpy(x[s:s + batch]).to(bench.device))
        out.append(f.float().cpu().numpy())
        spent += bench.now() - t
    return np.concatenate(out), spent


def run_embed(model, bench: Bench, x: np.ndarray, args) -> list[dict]:
    rows = []
    for b in args.embed_batches:
        def one(b=b):
            bench.reset_peak()
            embed_all(model, bench, x[:b], b)                 # warm-up (cuDNN's algorithm search), not counted
            n = min(args.embed_images, len(x)) // b * b
            _, spent = embed_all(model, bench, x[:n], b)
            return {"batch": b, "images": n, "seconds": round(spent, 2), "ms_per_image": round(1000 * spent / n, 1),
                    "peak_mib": bench.peak_mib()}
        r = guarded(bench, one)
        rows.append(r if "oom" not in r else {"batch": b, **r})
        print(f"embed batch {b}: {rows[-1]}", flush=True)
    return rows


def fit_head(f_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """sklearn's multinomial LogisticRegression objective at C, C * sum(cross-entropy) + |W|^2 / 2, on standardised
    features, by L-BFGS in float64 on the CPU: (W, b, iterations)."""
    X = torch.from_numpy(f_train).double()
    y = torch.from_numpy(y_train)
    W = torch.zeros(X.shape[1], n_classes, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n_classes, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=1000, tolerance_grad=1e-8, line_search_fn="strong_wolfe")
    calls = [0]

    def closure():
        opt.zero_grad()
        loss = HEAD_C * F.cross_entropy(X @ W + b, y, reduction="sum") + 0.5 * (W * W).sum()
        loss.backward()
        calls[0] += 1
        return loss
    opt.step(closure)
    return W.detach(), b.detach(), calls[0]


def macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp, fn = int(((pred == c) & (y != c)).sum()), int(((pred != c) & (y == c)).sum())
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def run_head(model, bench: Bench, x: np.ndarray, y: np.ndarray, photos: list[str], n_classes: int, args) -> dict:
    bench.reset_peak()
    feats, spent = embed_all(model, bench, x, FIT_BATCH)
    if args.emb_out:
        args.emb_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.emb_out, feats)
    # Half the photos train the head and the other half score it, so no photo's patches are on both sides.
    order = sorted(set(photos))
    train_photos = set(order[0::2])
    tr = np.array([p in train_photos for p in photos])
    mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
    z = (feats - mu) / sd
    t = time.perf_counter()
    W, b, calls = fit_head(z[tr], y[tr], n_classes)
    fit_s = time.perf_counter() - t
    pred = (torch.from_numpy(z).double() @ W + b).argmax(1).numpy()
    out = {"images": len(x), "embed_seconds": round(spent, 1), "ms_per_image": round(1000 * spent / len(x), 1),
           "peak_mib": bench.peak_mib(), "head_fit_seconds": round(fit_s, 1), "head_lbfgs_calls": calls,
           "head_train": {"patches": int(tr.sum()), "photos": len(train_photos),
                          "accuracy": round(float((pred[tr] == y[tr]).mean()), 4)},
           "head_val": {"patches": int((~tr).sum()), "photos": len(order) - len(train_photos),
                        "accuracy": round(float((pred[~tr] == y[~tr]).mean()), 4),
                        "macro_f1": round(macro_f1(pred[~tr], y[~tr], n_classes), 4)}}
    print(f"head: {out}", flush=True)
    return out


def trainable(model, blocks: str) -> list[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    if blocks == "all":
        mods = [model]
    else:
        k = int(blocks.removeprefix("last"))
        mods = list(model.blocks[-k:]) + [model.norm]
    params = [p for m in mods for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    return params


def run_ft(model, bench: Bench, x: np.ndarray, y: np.ndarray, n_classes: int, pristine: dict, args) -> list[dict]:
    rows = []
    for blocks in args.ft_blocks:
        for b in args.ft_batches:
            def one(blocks=blocks, b=b):
                model.load_state_dict(pristine)
                params = trainable(model, blocks)
                head = torch.nn.Linear(2 * model.embed_dim, n_classes).to(bench.device)
                opt = torch.optim.AdamW(params + list(head.parameters()), lr=1e-5, weight_decay=1e-4)
                bench.reset_peak()
                times, losses = [], []
                for step in range(args.ft_warmup + args.ft_steps):
                    s = (step * b) % (len(x) - b)
                    xb = torch.from_numpy(x[s:s + b]).to(bench.device)
                    yb = torch.from_numpy(y[s:s + b]).to(bench.device)
                    t = bench.now()
                    loss = F.cross_entropy(head(cls_mean(model, xb)), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    dt = bench.now() - t
                    if step >= args.ft_warmup:
                        times.append(dt)
                        losses.append(round(float(loss.detach()), 4))
                med = float(np.median(times))
                return {"blocks": blocks, "batch": b, "trainable_m": round(sum(p.numel() for p in params) / 1e6, 1),
                        "step_s": round(med, 3), "seconds_per_image": round(med / b, 4), "losses": losses,
                        "peak_mib": bench.peak_mib()}
            r = guarded(bench, one)
            rows.append(r if "oom" not in r else {"blocks": blocks, "batch": b, **r})
            print(f"ft {blocks} batch {b}: {rows[-1]}", flush=True)
            for p in model.parameters():
                p.grad = None
            if bench.cuda:
                torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad_(False)
    model.load_state_dict(pristine)
    return rows


def compare(files: list[Path]) -> dict:
    ref = np.load(files[0]).astype(np.float64)
    out = {"reference": str(files[0]), "others": []}
    for f in files[1:]:
        e = np.load(f).astype(np.float64)
        cos = (ref * e).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(e, axis=1))
        out["others"].append({"file": str(f), "rows": len(e), "cosine_min": float(cos.min()),
                              "cosine_median": float(np.median(cos)),
                              "max_abs_diff_rel": float(np.abs(ref - e).max() / np.abs(ref).max())})
        print(json.dumps(out["others"][-1]), flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ints = lambda s: [int(v) for v in s.split(",")]                     # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--patches", type=Path, help="gpu_tests/export_patches.py's folder")
    ap.add_argument("--out", type=Path, required=True, help="results JSON")
    ap.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (default: torch's own)")
    ap.add_argument("--modes", default="embed,head,ft")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--weights-sha256", default=WEIGHTS_SHA256, help="'' skips the check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-batches", type=ints, default=[1, 8, 32, 64])
    ap.add_argument("--embed-images", type=int, default=512, help="patches timed per batch size (P5 timed 512)")
    ap.add_argument("--emb-out", type=Path, help="head mode: where its embeddings go (.npy), for --compare")
    ap.add_argument("--ft-blocks", type=lambda s: s.split(","), default=["last2", "all"])
    ap.add_argument("--ft-batches", type=ints, default=[8, 16, 32])
    ap.add_argument("--ft-warmup", type=int, default=1)
    ap.add_argument("--ft-steps", type=int, default=3)
    ap.add_argument("--no-cudnn-benchmark", action="store_true")
    ap.add_argument("--compare", type=Path, nargs="+", help="embedding files to compare against the first; no model")
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.compare:
        args.out.write_text(json.dumps(compare(args.compare), indent=1) + "\n")
        return
    if not args.patches:
        ap.error("--patches is required unless --compare")
    modes = [m for m in args.modes.split(",") if m]
    if set(modes) - {"embed", "head", "ft"}:
        ap.error(f"unknown modes {sorted(set(modes) - {'embed', 'head', 'ft'})}")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("--device cuda: torch.cuda.is_available() is False")
        torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    torch.manual_seed(args.seed)
    import timm
    bench = Bench(device)
    manifest = json.loads((args.patches / "manifest.json").read_text())
    x = np.load(args.patches / "inputs.npy")
    y = np.load(args.patches / "labels.npy")
    n_classes = len(manifest["classes"])
    result = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "env": {**environment(device), "timm": timm.__version__},
              "data": {"source": manifest["source"], "n": len(x)},
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(result["env"]), flush=True)
    t0 = time.perf_counter()
    model = load_dinov3(args.weights, args.weights_sha256 or None)
    pristine = {k: v.clone() for k, v in model.state_dict().items()}   # on the CPU: no device memory
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    result["load_s"] = round(time.perf_counter() - t0, 2)
    for mode in modes:
        torch.manual_seed(args.seed)
        if mode == "embed":
            result["embed"] = run_embed(model, bench, x, args)
        elif mode == "head":
            result["head"] = run_head(model, bench, x, y, manifest["photos"], n_classes, args)
        else:
            result["ft"] = run_ft(model, bench, x, y, n_classes, pristine, args)
        args.out.write_text(json.dumps(result, indent=1) + "\n")          # after each mode, so a crash keeps the rest
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
