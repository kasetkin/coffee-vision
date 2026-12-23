"""ML-46 P4: where the segmenter's CPU and card runs part, and why: every point draw of the first epoch, recorded.

    PYTHONPATH=/workspace python analysis/ml46/p4_trace.py cpu --out outputs/ml46_p4/trace_cpu.jsonl    # any CPU
    PYTHONPATH=. python analysis/ml46/p4_trace.py card --out outputs/ml46_p4/trace_card.jsonl           # bighome
    PYTHONPATH=/workspace python analysis/ml46/p4_trace.py helper --out outputs/ml46_p4/trace_helper.jsonl
    PYTHONPATH=. python analysis/ml46/p4_trace.py compare trace_cpu.jsonl trace_card.jsonl

P4's run again (pass19, seed 123, from xl0_v8 at 2e-5, 4+4 a batch), one line a photo: its step, the photo, some values
of its embedding, how many pixels were wrong when its points were drawn, the random state after them, its loss. `cpu`
also trains --twins more decoders on their own (<out>.noise<seed>.jsonl), their embeddings off by noise of the card's
size, each with its own noise and points, until its random state leaves the first one's. `card` encodes as seg_finetune does, a batch handed over at
once; `helper` does the same through this branch's helper on the CPU, so it tells the messages from the card.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from p4_divergence import Frames, replayed

from coffeecv import model_io
from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig

NOISE = 1.7e-5


def state_of(rng: np.random.Generator) -> str:
    return hashlib.sha256(json.dumps(rng.bit_generator.state, sort_keys=True).encode()).hexdigest()[:12]


class Run:
    """One decoder's training: its optimizer, its random stream and its trace."""

    def __init__(self, model, p, steps: int, out: Path):
        self.model, self.p, self.out = model, p, out.open("w")
        self.rng = np.random.default_rng(123)
        model.mask_decoder.train()
        for q in model.mask_decoder.parameters():
            q.requires_grad_(True)
        self.opt = torch.optim.AdamW(model.mask_decoder.parameters(), lr=p.lr, weight_decay=p.weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=2 * steps, eta_min=p.lr_min)

    def photo(self, step: int, emb, lab, box, k: int, with_points: bool, of: int) -> float:
        points, wrong, n = None, None, None
        if with_points:
            with torch.no_grad():
                box_only, _ = ft.decode(self.model, emb, box, k)
            wrong = int(((lab != ft.IGNORE) & ((box_only > 0) != (lab == 1))).sum())
            n = int(self.rng.integers(1, self.p.max_points + 1))
            points = ft.error_points(box_only, lab, n, self.rng)
        logits, iou = ft.decode(self.model, emb, box, k, points)
        loss = ft.losses(logits, iou, lab, self.p)["total"] / of
        loss.backward()
        flat = emb.flatten()
        self.out.write(json.dumps({"step": step, "wrong": wrong, "n": n, "rng": state_of(self.rng),
                                   "loss": float(loss.detach()), "norm": float(flat.norm()),
                                   "emb": [float(v) for v in flat[:: len(flat) // 64]]}) + "\n")
        return float(loss.detach())

    def end_step(self) -> None:
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad()
        self.out.flush()


def twin_of(model):
    """The same networks, with a decoder of its own."""
    twin = copy.copy(model)
    twin._modules = dict(model._modules)
    twin._modules["mask_decoder"] = copy.deepcopy(model.mask_decoder)
    return twin


def train(device: str, out: Path, twins: int, first_noise: int) -> None:
    torch.set_num_threads(8)
    torch.manual_seed(123)
    cfg = RunConfig.from_params_yaml()
    p = replace(ft.FtParams.from_config(cfg), lr=2e-5)
    rows = [r for r in ft.label_rows("pass19") if r["role"] in ft.TRAIN_ROLES]
    predictor, wsha = ft.build_sam(p.weights)
    model = predictor.model
    ft.load_init(model, REPO_ROOT / "models/seg/xl0_v8.pt", wsha, cfg)
    side = ft.encoder_frame(model)
    data = ft.TrainSet([], side)
    data.items = Frames(rows, side)
    for i, r in enumerate(rows):
        (data.pos if r["role"] == "train" else data.neg).append(i)
    steps = math.ceil(len(data.pos) / ft.batch_split(data, p)[0])
    k, aug = ft.output_index(cfg.seg_mask_select), ft.build_augment(p.augment, 123)
    encoder, noisy = None, {}          # noisy: noise seed -> (run, its noise)
    if device == "cpu":
        noisy = {s: (Run(twin_of(model), p, steps, out.with_suffix(f".noise{s}.jsonl")),
                     torch.Generator().manual_seed(s)) for s in range(first_noise, first_noise + twins)}
    else:
        encoder = (CpuHelper(model, p.weights, wsha, side) if device == "helper"
                   else ft.Encoder(model, p.weights, wsha, "cuda", None))
        data.items.pool = ThreadPoolExecutor(3)        # two processes' networks are in memory
    run = Run(model, p, steps, out)
    t, point_steps, total = time.perf_counter(), 0, 0.0
    for step, (samples, with_points) in enumerate(replayed(data, p, run.rng, aug), 1):
        point_steps += with_points
        for twin, _ in noisy.values():     # its batch is the first one's while their states agree
            twin.rng.bit_generator.state = run.rng.bit_generator.state
        if encoder is not None:
            waiting = [encoder.frame(photo) for photo, _, _ in samples]
        for j, (photo, lab, box) in enumerate(samples):
            lab = torch.from_numpy(lab)
            if encoder is not None:
                emb = waiting[j]()
            else:
                ih, iw = photo.shape[:2]
                x = np.zeros((1, 3, side, side), dtype=np.float32)
                x[0, :, :ih, :iw] = model_io._to_chw_normalised(photo, model_io.SAM_MEAN, model_io.SAM_STD)
                with torch.no_grad():
                    emb = model.image_encoder(torch.from_numpy(x))
            total += run.photo(step, emb, lab, box, k, with_points, len(samples)) / steps
            for twin, gen in noisy.values():
                noise = torch.randn(emb.shape, generator=gen)
                twin.photo(step, emb + noise * (NOISE * emb.norm() / noise.norm()), lab, box, k, with_points,
                           len(samples))
        run.end_step()
        for s, (twin, _) in list(noisy.items()):
            twin.end_step()
            if state_of(twin.rng) != state_of(run.rng):
                print(f"step {step}: noise {s}'s random stream left the first's", flush=True)
                del noisy[s]
        if step % 10 == 0:
            print(f"step {step}/{steps}: {time.perf_counter() - t:.0f} s", flush=True)
    if encoder is not None:
        encoder.close()
    print(f"{device}: train_total {total:.5f}, point_steps {point_steps}"
          + (f"; of {twins} noisy runs, {len(noisy)} never left its random stream" if twins else ""))


class CpuHelper:
    """seg_finetune.Encoder's submit through this branch's card.py and card_helper.py on the CPU, whatever checkout
    PYTHONPATH names (the one with the photos may not have them)."""

    def __init__(self, model, weights: str, wsha: str, side: int):
        import importlib.util
        here = Path(__file__).resolve().parents[2] / "coffeecv"
        spec = importlib.util.spec_from_file_location("card_of_branch", here / "card.py")
        card = importlib.util.module_from_spec(spec)
        sys.modules["card_of_branch"] = card
        spec.loader.exec_module(card)

        def on_cpu(x):
            with torch.no_grad():
                return model.image_encoder(torch.from_numpy(x)).numpy()
        self.side = side
        self.card = card.Card(weights, wsha, (1, 3, side, side), on_cpu, [
            sys.executable, str(here / "card_helper.py"), "--network", weights, "--device", "cpu", "--threads", "8"])

    def frame(self, photo: np.ndarray):
        ih, iw = photo.shape[:2]
        x = np.zeros((1, 3, self.side, self.side), dtype=np.float32)
        x[0, :, :ih, :iw] = model_io._to_chw_normalised(photo, model_io.SAM_MEAN, model_io.SAM_STD)
        future = self.card.submit(x)
        return lambda: torch.from_numpy(future.result()[0])

    def close(self) -> None:
        self.card.close()


def compare(a: Path, b: Path) -> None:
    ra, rb = ([json.loads(x) for x in p.read_text().splitlines()] for p in (a, b))
    draws = [r["wrong"] for r in ra if r["wrong"] is not None]
    print(f"{len(ra)} and {len(rb)} photos; {a.name}: {len(draws)} draws, {sum(w < 2 for w in draws)} with 0 or 1 "
          f"wrong pixels, lowest {min(draws)}")
    worst = 0.0
    for i, (x, y) in enumerate(zip(ra, rb, strict=False)):
        e, f = np.array(x["emb"]), np.array(y["emb"])
        gap = float(np.linalg.norm(e - f) / np.linalg.norm(e))
        if x["rng"] != y["rng"] or gap > 1e-3:
            print(f"photo {i}, step {x['step']}: random state {'same' if x['rng'] == y['rng'] else 'DIFFERS'}, "
                  f"embedding apart by {gap:.1e} (largest before: {worst:.1e})")
            for r in (*zip(ra[max(0, i - 2):i + 1], rb[max(0, i - 2):i + 1], strict=True),):
                print("  ", *({k: v for k, v in q.items() if k != "emb"} for q in r))
            return
        worst = max(worst, gap)
    print(f"the same random state at every photo; embeddings apart by at most {worst:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["cpu", "card", "helper", "compare"])
    ap.add_argument("files", type=Path, nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--twins", type=int, default=0, help="cpu: noisy runs beside it")
    ap.add_argument("--first-noise", type=int, default=1, help="cpu: the first noisy run's noise seed")
    args = ap.parse_args()
    if args.what == "compare":
        compare(*args.files)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        train(args.what, args.out, args.twins if args.what == "cpu" else 0, args.first_noise)
