"""ML-46 P4: can a difference the size of the card's change which photos and points the segmenter trains on?

    PYTHONPATH=/workspace python analysis/ml46/p4_divergence.py --steps 40      # any checkout with pass19's photos

Two decoders train in step on the CPU, from xl0_v8 as P4's runs do (seed 123, 2e-5, 4+4 a batch). A gets the encoder's
embedding, B the same with Gaussian noise of the card's measured size (relative L2 1.7e-5: 1 - cosine 1.4e-10). For
each photo trained with points, B draws from the random state A drew from: when the states after the draw differ, two
separate runs would have parted there. B is then given A's state and points, so what is left between A and B is the
noise alone. Prints the parting points, and how far the losses and the weights are apart.

    PYTHONPATH=/workspace python analysis/ml46/p4_divergence.py --replay      # an hour

--replay: every training photo, in the real run's order and learning rates, for its whole first epoch, so A is P4's CPU
run again; its loss and point steps, printed at the end, say whether it is (outputs/ml46_p4/ml46_cpu_toy.json).
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import torch

from coffeecv import model_io
from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig


class Frames:
    """ft.TrainSet's items, each made as it makes them but when it is needed: together they need 6 GB."""

    def __init__(self, rows: list[dict], side: int):
        self.rows, self.side, self.ready, self.pool = rows, side, {}, ThreadPoolExecutor(6)

    def make(self, i: int) -> tuple:
        rgb, mask = ft.load_pair(self.rows[i])
        small = model_io.sam_resize(rgb, self.side).astype(ft.FRAME_DTYPE)
        return small, ft.label_at(mask, small.shape[:2]), ft.whole_box(*rgb.shape[:2])

    def prepare(self, wanted: list[int]) -> None:
        self.ready = dict(zip(wanted, self.pool.map(self.make, wanted), strict=True))

    def __getitem__(self, i: int) -> tuple:
        return self.ready[i]


def replayed(data: ft.TrainSet, p: ft.FtParams, rng: np.random.Generator, aug):
    """ft.epoch_batches itself, each batch's photos made just before it asks for them: a copy of `rng` tells which."""
    n_pos, n_neg = ft.batch_split(data, p)
    peek = copy.deepcopy(rng)
    order = peek.permutation(data.pos)
    batches = ft.epoch_batches(data, p, rng, aug)
    for s in range(math.ceil(len(data.pos) / n_pos)):
        if s:
            peek = copy.deepcopy(rng)
        data.items.prepare([int(i) for i in (*order[s * n_pos:(s + 1) * n_pos], *peek.choice(data.neg, n_neg))])
        yield next(batches)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--photos", type=int, default=120, help="training photos loaded, half of them negatives")
    ap.add_argument("--noise", type=float, default=1.7e-5)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(123)
    cfg = RunConfig.from_params_yaml()
    p = replace(ft.FtParams.from_config(cfg), lr=2e-5)
    rows = ft.label_rows("pass19")
    half = args.photos // 2
    if not args.replay:
        rows = [r for role in ft.TRAIN_ROLES
                for r in random.Random(46).sample([x for x in rows if x["role"] == role], half)]
    predictor, wsha = ft.build_sam(p.weights)
    a = predictor.model
    ft.load_init(a, REPO_ROOT / "models/seg/xl0_v8.pt", wsha, cfg)
    side = ft.encoder_frame(a)
    t = time.perf_counter()
    if args.replay:
        rows = [r for r in rows if r["role"] in ft.TRAIN_ROLES]
        data = ft.TrainSet([], side)
        data.items = Frames(rows, side)
        for i, r in enumerate(rows):
            (data.pos if r["role"] == "train" else data.neg).append(i)
    else:
        data = ft.TrainSet(rows, side)
    epoch = math.ceil(len(data.pos) / ft.batch_split(data, p)[0])
    if args.replay:
        args.steps = epoch
    print(f"{len(data.pos)} positives and {len(data.neg)} negatives: {time.perf_counter() - t:.0f} s", flush=True)
    b = copy.copy(a)
    b._modules = dict(a._modules)
    b._modules["mask_decoder"] = copy.deepcopy(a.mask_decoder)
    nets, opts = (a, b), []
    for m in nets:
        m.mask_decoder.train()
        for q in m.mask_decoder.parameters():
            q.requires_grad_(True)
        opts.append(torch.optim.AdamW(m.mask_decoder.parameters(), lr=p.lr, weight_decay=p.weight_decay))
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=2 * epoch, eta_min=p.lr_min) for o in opts]
    start = [q.detach().clone() for q in a.mask_decoder.parameters()]
    k, aug, rng = ft.output_index(cfg.seg_mask_select), ft.build_augment(p.augment, 123), np.random.default_rng(123)
    other, gen = np.random.default_rng(0), torch.Generator().manual_seed(1)
    drawn = parted = step = point_steps = 0
    train_total = 0.0
    first, gaps, t = None, [], time.perf_counter()
    while step < args.steps:
        for samples, with_points in (replayed if args.replay else ft.epoch_batches)(data, p, rng, aug):
            step += 1
            point_steps += with_points
            for o in opts:
                o.zero_grad()
            total = [0.0, 0.0]
            for photo, lab, box in samples:
                lab = torch.from_numpy(lab)
                ih, iw = photo.shape[:2]
                x = np.zeros((1, 3, side, side), dtype=np.float32)
                x[0, :, :ih, :iw] = model_io._to_chw_normalised(photo, model_io.SAM_MEAN, model_io.SAM_STD)
                with torch.no_grad():
                    emb = a.image_encoder(torch.from_numpy(x))
                noise = torch.randn(emb.shape, generator=gen)
                embs = (emb, emb + noise * (args.noise * emb.norm() / noise.norm()))
                points = None
                if with_points:
                    before = rng.bit_generator.state
                    with torch.no_grad():
                        ma, mb = (ft.decode(m, e, box, k)[0] for m, e in zip(nets, embs, strict=True))
                    points = ft.error_points(ma, lab, int(rng.integers(1, p.max_points + 1)), rng)
                    other.bit_generator.state = before
                    ft.error_points(mb, lab, int(other.integers(1, p.max_points + 1)), other)
                    drawn += 1
                    if other.bit_generator.state != rng.bit_generator.state:
                        parted += 1
                        wrong = [int(((lab != ft.IGNORE) & ((q > 0) != (lab == 1))).sum()) for q in (ma, mb)]
                        first = first or step
                        print(f"  step {step}: the random streams part; wrong pixels {wrong[0]} and {wrong[1]}", flush=True)
                for i, (m, e) in enumerate(zip(nets, embs, strict=True)):
                    logits, iou = ft.decode(m, e, box, k, points)
                    loss = ft.losses(logits, iou, lab, p)["total"] / len(samples)
                    loss.backward()
                    total[i] += float(loss.detach())
            for o in (*opts, *scheds):
                o.step()
            train_total += total[0] / args.steps
            gaps.append(abs(total[0] - total[1]) / total[0])
            if step % 5 == 0:
                print(f"step {step}: {time.perf_counter() - t:.0f} s, loss {total[0]:.6f} and {total[1]:.6f}", flush=True)
            if step == args.steps:
                break
    pa, pb = ([q.detach() for q in m.mask_decoder.parameters()] for m in nets)
    moved = sum(float(((x - s) ** 2).sum()) for x, s in zip(pa, start, strict=True)) ** 0.5
    apart = sum(float(((x - y) ** 2).sum()) for x, y in zip(pa, pb, strict=True)) ** 0.5
    print(f"{step} steps, {drawn} draws of points: the streams would part at {parted}, first at step {first}\n"
          f"with the draws kept the same: loss apart by at most {max(gaps):.1e} of itself, median "
          f"{np.median(gaps):.1e}; decoders apart by {apart / moved:.1e} of the distance trained\n"
          f"A: train_total {train_total:.5f}, point_steps {point_steps}")


if __name__ == "__main__":
    main()
