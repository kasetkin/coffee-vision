"""Can this device train an EfficientViT-SAM-XL0 segmenter, and how fast? A test-only benchmark (gpu_tests/README.md).

Standalone on purpose: it imports nothing from coffeecv, and runs on Python >= 3.10 with torch >= 1.10, so one copy
serves every GPU's environment (an old card's from-source torch 1.x and a current torch 2.x alike) and the numbers
come from the same code. It needs torch, torchvision (the vendored EfficientViT imports its transforms; no CUDA ops needed), numpy,
Pillow, segment-anything==1.0 and the vendored EfficientViT at third_party/efficientvit.

The data is real: --photos, the PNG photo + mask pairs gpu_tests/export_photos.py writes at XL0's 1024 frame (padding
marked 255 in the mask and left out of the loss and the IoU). The first --train-images pairs train, the next
--val-images validate; the timing modes use the first pairs. Model quality is not compared here, only whether the
device trains and how fast. Every pass is float32 at the 1024 frame.

Modes (--modes, comma-separated):

    encode   the frozen image encoder alone, under no_grad, at each --encode-batches size: images/s, peak memory
    step     the production training step (coffeecv/seg_finetune.py): per image, the frozen encoder under no_grad,
             then prompt encoder + mask decoder with a whole-image box, loss on output multi3 upsampled to 1024
             (20 x focal + dice + IoU-head MSE), gradients accumulated over --batch images, one AdamW step on the
             decoder. Reported per step and split into encoder / decoder time
    full     the same step with the image encoder trainable too (BatchNorm statistics frozen), one image per
             backward: shows whether full fine-tuning fits in memory at all
    train    a short decoder-only run (--train-images, --val-images, --epochs): loss and val IoU per epoch, to show
             the device trains, not only runs

A pass that runs out of device memory is recorded as {"oom": true} and the next one runs. Results go to --out as
JSON, with the environment (torch, CUDA, cuDNN, device, threads, CPU) they were measured in.

    python gpu_tests/xl0_bench.py --photos outputs/gpu_tests/photos --device cuda --out gpu_tests/gtx770_test/results/cuda.json
    python gpu_tests/xl0_bench.py --photos outputs/gpu_tests/photos --device cpu --threads 16 --out .../cpu16.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SIDE = 1024                                   # XL0's encoder frame and SAM's prompt frame
IGNORE = 255                                  # the mask's padding
OUTPUT = 3                                    # multi3, the output the production fine-tune trains
MEAN = np.array([123.675, 116.28, 103.53], np.float32) / 255   # SAM's normalisation (coffeecv/model_io.py)
STD = np.array([58.395, 57.12, 57.375], np.float32) / 255
XL0_SHA256 = "9bc2f87bd23d6e6d1f7b5beff910f98835c7c333fac73e695bac0bec685968f8"   # params.yaml seg_weights_sha256
# coffeecv/seg_finetune.py FtParams defaults, which params.yaml's seg_ft keeps
LR, WEIGHT_DECAY, FOCAL_WEIGHT, DICE_WEIGHT, IOU_WEIGHT, FOCAL_GAMMA, FOCAL_ALPHA = 1e-4, 1e-4, 20.0, 1.0, 1.0, 2.0, 0.25


# ---------------------------------------------------------------- data

class Pair:
    """One exported photo: uint8 RGB SIDE x SIDE x 3, uint8 mask SIDE x SIDE (1 bean, 0 not, IGNORE padding), and
    its whole-image box in the prompt frame."""

    def __init__(self, folder: Path, item: dict):
        self.rgb = np.array(Image.open(folder / item["photo"]).convert("RGB"))
        self.mask = np.array(Image.open(folder / item["mask"]))
        self.box = np.array(item["box"], np.float32)
        if self.rgb.shape != (SIDE, SIDE, 3) or self.mask.shape != (SIDE, SIDE):
            raise ValueError(f"{item['photo']}: {self.rgb.shape} / {self.mask.shape}, expected {SIDE} x {SIDE}")


def load_pairs(folder: Path, start: int, n: int) -> list[Pair]:
    items = json.loads((folder / "manifest.json").read_text())["items"]
    if start + n > len(items):
        sys.exit(f"{folder}: {len(items)} pairs, {start + n} needed")
    return [Pair(folder, it) for it in items[start:start + n]]


def to_input(rgbs: list[np.ndarray]) -> torch.Tensor:
    """uint8 RGB photos to the encoder's float32 input, B x 3 x SIDE x SIDE, SAM-normalised."""
    x = (np.stack(rgbs).astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ---------------------------------------------------------------- model

def load_xl0(efficientvit_dir: Path, weights: Path, expect_sha256: str | None):
    if expect_sha256:
        h = hashlib.sha256()
        with open(weights, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != expect_sha256:
            sys.exit(f"{weights}: sha256 {h.hexdigest()}, expected {expect_sha256}")
    sys.path.insert(0, str(efficientvit_dir))
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    model = create_efficientvit_sam_model("efficientvit-sam-xl0", pretrained=False)
    try:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
    except TypeError:                         # torch < 1.13 has no weights_only
        sd = torch.load(weights, map_location="cpu")
    model.load_state_dict(sd.get("state_dict", sd), strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decode(model, emb: torch.Tensor, box: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Output multi3's logits at SIDE x SIDE and its predicted IoU, for one image (seg_finetune.decode, box only)."""
    box_t = torch.from_numpy(box)[None].to(device)
    sparse, dense = model.prompt_encoder(points=None, boxes=box_t, masks=None)
    low, iou = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                  multimask_output=True)
    j = OUTPUT - 1
    up = F.interpolate(low[:, j:j + 1], (SIDE, SIDE), mode="bilinear", align_corners=False)
    return up[0, 0], iou[0, j]


def loss_of(logits: torch.Tensor, iou_pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """seg_finetune.losses: on the valid (non-padding) pixels, focal + soft dice + MSE of the IoU head against the
    achieved IoU."""
    valid = label != IGNORE
    x, t = logits[valid], (label[valid] == 1).float()
    prob = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, t, reduction="none")
    pt = prob * t + (1 - prob) * (1 - t)
    alpha = FOCAL_ALPHA * t + (1 - FOCAL_ALPHA) * (1 - t)
    focal = (alpha * (1 - pt) ** FOCAL_GAMMA * ce).mean()
    dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
    with torch.no_grad():
        iou_true = hard_iou(x > 0, t > 0)
    return FOCAL_WEIGHT * focal + DICE_WEIGHT * dice + IOU_WEIGHT * (iou_pred - iou_true) ** 2


def hard_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    union = (pred | target).sum()
    return (pred & target).sum().float() / union if union > 0 else torch.tensor(1.0, device=pred.device)


# ---------------------------------------------------------------- timing helpers

class Bench:
    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda"

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def now(self) -> float:
        self.sync()
        return time.perf_counter()

    def reset_peak(self) -> None:
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def peak_mib(self) -> float | None:
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if self.cuda else None


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def oom_result(bench: Bench, exc: BaseException) -> dict:
    msg = str(exc).splitlines()[0][:300]
    if bench.cuda:
        torch.cuda.empty_cache()
    return {"oom": True, "error": msg}


def guarded(bench: Bench, fn):
    """fn's result, or {"oom": True} when it runs out of memory (torch < 1.13 raises a plain RuntimeError)."""
    try:
        return fn()
    except RuntimeError as exc:
        if not is_oom(exc):
            raise
        return oom_result(bench, exc)


# ---------------------------------------------------------------- modes

def run_encode(model, bench: Bench, args) -> dict:
    pairs = load_pairs(args.photos, 0, max(args.encode_batches))
    out = {}
    for bs in args.encode_batches:
        def one(bs=bs):
            x = to_input([q.rgb for q in pairs[:bs]]).to(bench.device)
            bench.reset_peak()
            with torch.no_grad():
                for _ in range(args.warmup):
                    model.image_encoder(x)
                times = []
                for _ in range(args.iters):
                    t0 = bench.now()
                    model.image_encoder(x)
                    times.append(bench.now() - t0)
            med = float(np.median(times))
            return {"batch": bs, "seconds_per_batch": [round(t, 4) for t in times], "median_s": round(med, 4),
                    "images_per_s": round(bs / med, 3), "peak_mib": bench.peak_mib()}
        r = guarded(bench, one)
        out[str(bs)] = r
        print(f"encode batch {bs}: {r}", flush=True)
        if r.get("oom"):
            break                             # a larger batch will not fit either
    return out


def train_step(model, bench: Bench, opt, batch: list[Pair], full: bool) -> dict:
    """One optimiser step over `batch`, one image per forward/backward, as the production fine-tune does."""
    t_enc = t_dec = 0.0
    total = 0.0
    opt.zero_grad()
    for q in batch:
        x = to_input([q.rgb]).to(bench.device)
        label = torch.from_numpy(q.mask).to(bench.device)
        t0 = bench.now()
        if full:
            emb = model.image_encoder(x)
        else:
            with torch.no_grad():
                emb = model.image_encoder(x)
        t1 = bench.now()
        logits, iou = decode(model, emb, q.box, bench.device)
        loss = loss_of(logits, iou, label) / len(batch)
        loss.backward()
        t2 = bench.now()
        t_enc += t1 - t0
        t_dec += t2 - t1                      # full: includes the encoder's backward
        total += float(loss.detach())
    t0 = bench.now()
    opt.step()
    t_opt = bench.now() - t0
    return {"encoder_s": t_enc, "decoder_s": t_dec, "optimizer_s": t_opt, "step_s": t_enc + t_dec + t_opt,
            "loss": total}


def trainable(model, full: bool) -> list[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    parts = [model.mask_decoder] + ([model.image_encoder] if full else [])
    params = [p for m in parts for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    model.eval()                              # BatchNorm statistics stay frozen; dropout is off
    return params


def run_steps(model, bench: Bench, args, full: bool) -> dict:
    name = "full" if full else "step"
    batch_size = args.full_batch if full else args.batch
    n_steps = args.full_steps if full else args.steps

    def go():
        params = trainable(model, full)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
        data = load_pairs(args.photos, 0, batch_size)
        bench.reset_peak()
        for _ in range(args.warmup_steps):
            train_step(model, bench, opt, data, full)
        rows = [train_step(model, bench, opt, data, full) for _ in range(n_steps)]
        med = {k: round(float(np.median([r[k] for r in rows])), 4) for k in ("encoder_s", "decoder_s", "optimizer_s", "step_s")}
        return {"batch": batch_size, "steps": n_steps, "median": med,
                "seconds_per_image": round(med["step_s"] / batch_size, 4),
                "steps_s": [round(r["step_s"], 4) for r in rows], "peak_mib": bench.peak_mib()}
    r = guarded(bench, go)
    trainable(model, False)
    for p in model.mask_decoder.parameters():
        p.grad = None
    for p in model.image_encoder.parameters():
        p.grad = None
    print(f"{name}: {r}", flush=True)
    return r


def run_train(model, bench: Bench, args) -> dict:
    def go():
        params = trainable(model, False)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
        t0 = time.perf_counter()
        train = load_pairs(args.photos, 0, args.train_images)
        val = load_pairs(args.photos, args.train_images, args.val_images)
        loaded = time.perf_counter() - t0
        rng = np.random.default_rng(args.seed)
        history = [{"epoch": 0, "val_iou": val_iou(model, bench, val)}]
        print(f"train: {len(train)} + {len(val)} photos loaded in {loaded:.0f} s; epoch 0 {history[0]}", flush=True)
        bench.reset_peak()
        for epoch in range(1, args.epochs + 1):
            t0 = bench.now()
            order = rng.permutation(len(train))
            losses = []
            for s in range(0, len(order), args.batch):
                batch = [train[i] for i in order[s:s + args.batch]]
                losses.append(train_step(model, bench, opt, batch, False)["loss"])
            seconds = bench.now() - t0
            row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
                   "val_iou": val_iou(model, bench, val), "seconds": round(seconds, 1),
                   "seconds_per_image": round(seconds / len(train), 4)}
            history.append(row)
            print(f"train: {row}", flush=True)
        return {"train_images": args.train_images, "val_images": args.val_images, "batch": args.batch,
                "history": history, "peak_mib": bench.peak_mib()}
    r = guarded(bench, go)
    trainable(model, False)
    return r


def val_iou(model, bench: Bench, val: list[Pair]) -> float:
    ious = []
    with torch.no_grad():
        for q in val:
            emb = model.image_encoder(to_input([q.rgb]).to(bench.device))
            logits, _ = decode(model, emb, q.box, bench.device)
            label = torch.from_numpy(q.mask).to(bench.device)
            valid = label != IGNORE
            ious.append(float(hard_iou(logits[valid] > 0, label[valid] == 1)))
    return round(float(np.mean(ious)), 5)


# ---------------------------------------------------------------- environment

def environment(device: torch.device) -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "mkldnn": torch.backends.mkldnn.is_available(), "mkl": torch.backends.mkl.is_available(),
           "threads": torch.get_num_threads(), "numpy": np.__version__, "cpu": cpu_model()}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, capability=f"{props.major}.{props.minor}",
                   gpu_memory_mib=round(props.total_memory / 2 ** 20), cudnn_benchmark=torch.backends.cudnn.benchmark,
                   arch_list=torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else None)
    return env


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (default: torch's own)")
    ap.add_argument("--photos", type=Path, required=True, help="gpu_tests/export_photos.py's folder (manifest.json)")
    ap.add_argument("--out", type=Path, required=True, help="results JSON")
    ap.add_argument("--modes", default="encode,step,full,train")
    ap.add_argument("--efficientvit-dir", type=Path, default=REPO / "third_party" / "efficientvit")
    ap.add_argument("--weights", type=Path, default=REPO / "models_pretrained" / "efficientvit_sam" / "efficientvit_sam_xl0.pt")
    ap.add_argument("--weights-sha256", default=XL0_SHA256, help="'' skips the check")
    ap.add_argument("--seed", type=int, default=0, help="torch's seed and the train mode's photo order")
    ap.add_argument("--encode-batches", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4, 8])
    ap.add_argument("--warmup", type=int, default=2, help="untimed encoder passes before timing")
    ap.add_argument("--iters", type=int, default=5, help="timed encoder passes per batch size")
    ap.add_argument("--batch", type=int, default=8, help="images per optimiser step (step, train)")
    ap.add_argument("--steps", type=int, default=3, help="timed steps (step)")
    ap.add_argument("--warmup-steps", type=int, default=1)
    ap.add_argument("--full-batch", type=int, default=2, help="images per optimiser step (full)")
    ap.add_argument("--full-steps", type=int, default=3)
    ap.add_argument("--train-images", type=int, default=200)
    ap.add_argument("--val-images", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--no-cudnn-benchmark", action="store_true")
    args = ap.parse_args(argv)

    modes = [m for m in args.modes.split(",") if m]
    unknown = set(modes) - {"encode", "step", "full", "train"}
    if unknown:
        ap.error(f"unknown modes {sorted(unknown)}")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("--device cuda: torch.cuda.is_available() is False")
        torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    torch.manual_seed(args.seed)
    bench = Bench(device)
    result = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "env": environment(device), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(result["env"]), flush=True)
    t0 = time.perf_counter()
    model = load_xl0(args.efficientvit_dir, args.weights, args.weights_sha256 or None)
    pristine = {k: v.clone() for k, v in model.state_dict().items()}   # on the CPU: no device memory
    model = model.to(device)
    result["load_s"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        model.load_state_dict(pristine)       # every mode starts from the pretrained weights: step and full train them
        torch.manual_seed(args.seed)
        if mode == "encode":
            result["encode"] = run_encode(model, bench, args)
        elif mode in ("step", "full"):
            result[mode] = run_steps(model, bench, args, full=mode == "full")
        else:
            result["train"] = run_train(model, bench, args)
        args.out.write_text(json.dumps(result, indent=1) + "\n")   # after each mode, so a crash keeps the rest
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
