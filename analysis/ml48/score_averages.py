"""ML-48 P2, P3: the averages, the kept epochs and xl0_v8 on ML-47's validation photos. No test photo; nothing chosen.

    python -m analysis.ml48.score_averages score --shard 0/2      # one of two processes, on bighome's CPU at 4 threads (D8)
    python -m analysis.ml48.score_averages report --to analysis/ml48/validation.txt

score: each photo is encoded once and decoded by every model as in training (seg_finetune.decode): its mask's share of
the photo and, on beans, the IoU with the label, as seg_finetune.evaluate gives them. pred5_<run> is D7's reference: the
mean of the five best epochs' outputs before the threshold. Run again, it goes on where it stopped; other decoders than
the ones --out was started with are refused.

report: F2 at 1% (ML-47 D21), mean bean IoU, bean photos lost (ML-47 D6) and negatives masked at 1.745%. First the checks:
xl0_v8's known result, and each kept epoch against its run's photo results. Then the recipes against the kept epoch by
seed, the half-and-half check (R1), the midpoints (R2), the averages between runs with one left out (R3), and the photos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.ml48 import average_decoders as avg
from coffeecv import seg_finetune as ft
from coffeecv.config import RunConfig
from coffeecv.sam_loader import build_sam

THREADS = 4
USABLE, WRONG_IOU = 0.01745, 0.5                      # ML-47 D6
V8 = {"lost": 5, "masked": 7, "iou": 0.9730}          # ML-47's known validation result
FAILED = -0.005                                       # R2: the side fails if its midpoints average this far under the
#                                                       worse parent; about 1.5 lost bean photos, set before any score
INSIDE = ("last10", "half2", "best5")


def measure(logits: torch.Tensor, label: torch.Tensor, bean: bool) -> list[float]:
    """[mask's share of the photo] and on beans the IoU, as seg_finetune.evaluate's (held equal by a test)."""
    valid = label != ft.IGNORE
    mask = logits[valid] > 0
    out = [round(float(mask.float().mean()), 6)]
    return out + [round(float(ft.hard_iou(mask, label[valid] == 1)), 6)] if bean else out


def model_files(out: Path) -> tuple[dict[str, Path], dict[str, list[str]]]:
    """{model: its decoder file}, and {pred5 reference: the models whose outputs it averages}."""
    files = {avg.START: ft.MODEL_DIR / f"{avg.START}.pt"}
    refs = {}
    for run in avg.RUNS:
        best = avg.best_epochs(avg.photos_of(run)["epochs"], 5)
        files |= {f"{run}_e{e:02d}": avg.epoch_file(run, e) for e in best}
        refs[f"pred5_{run}"] = [f"{run}_e{e:02d}" for e in best]
    made = json.loads((out / "averages.json").read_text())
    return files | {n: out / "decoders" / f"{n}.pt" for n in made}, refs


def score(out: Path, shard: tuple[int, int], limit: int | None) -> None:
    torch.set_num_threads(THREADS)
    cfg = RunConfig.from_params_yaml()
    p = ft.FtParams.from_config(cfg)
    predictor, wsha = build_sam(p.weights)
    model = predictor.model
    files, refs = model_files(out)
    states, shas = {}, {}
    for name, f in files.items():
        ck = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        if (ck["base_weights_sha256"], ck["output"], ck["prompt"]) != (wsha, cfg.seg_mask_select, cfg.seg_prompt):
            raise SystemExit(f"{f}: other base weights, output or prompt")
        states[name], shas[name] = ck["mask_decoder"], hashlib.sha256(f.read_bytes()).hexdigest()
    meta = out / f"models_{shard[0]}of{shard[1]}.json"
    if meta.exists() and json.loads(meta.read_text()) != shas:
        raise SystemExit(f"{out} holds other decoders' results; give another --out")
    meta.write_text(json.dumps(shas, indent=1) + "\n")
    k, encoder = ft.output_index(cfg.seg_mask_select), ft.Encoder(model, p.weights, wsha)
    model.mask_decoder.eval()
    rows = [r for r in ft.label_rows("pass20") if r["role"] in ft.SELECT_ROLES][shard[0]::shard[1]][:limit]
    file = out / f"rows_{shard[0]}of{shard[1]}.jsonl"
    done = {json.loads(line)["id"] for line in file.read_text().splitlines()} if file.exists() else set()
    kept_logits = {m for ms in refs.values() for m in ms}
    t0 = time.perf_counter()
    with file.open("a") as f, torch.no_grad():
        for n, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            rgb, mask = ft.load_pair(r)
            emb, bean = encoder.photo(rgb), r["role"] == "val"
            label = torch.from_numpy(ft.label_in_frame(mask, encoder.side))
            box = torch.from_numpy(ft.whole_box(*rgb.shape[:2]))[None]
            got, logits = {}, {}
            for name, state in states.items():
                model.mask_decoder.load_state_dict(state)
                x, _ = ft.decode(model, emb, box, k)
                got[name] = measure(x, label, bean)
                if name in kept_logits:
                    logits[name] = x
            for name, members in refs.items():
                got[name] = measure(torch.stack([logits[m] for m in members]).mean(0), label, bean)
            f.write(json.dumps({"id": r["id"], "role": r["role"], "got": got}) + "\n")
            f.flush()
            print(f"shard {shard[0]}: {n}/{len(rows)}  {time.perf_counter() - t0:.0f} s", flush=True)
    encoder.close()


# ---------------------------------------------------------------- the report

def photos_by_model(out: Path, ids: dict[str, list[str]]) -> dict[str, dict[str, list[float]]]:
    """{model: seg_finetune.evaluate's lists}, in the order of `ids`."""
    rows = {r["id"]: r["got"] for f in sorted(out.glob("rows_*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    if missing := {i for v in ids.values() for i in v} - set(rows):
        raise SystemExit(f"{len(missing)} validation photos not scored")
    return {m: {"val_area": [rows[i][m][0] for i in ids["val"]], "val_iou": [rows[i][m][1] for i in ids["val"]],
                "neg_area": [rows[i][m][0] for i in ids["neg_select"]]} for m in rows[ids["val"][0]]}


def lost(p: dict[str, list[float]]) -> list[int]:
    return [i for i, (a, iou) in enumerate(zip(p["val_area"], p["val_iou"])) if a < USABLE or iou < WRONG_IOU]


def masked(p: dict[str, list[float]]) -> list[int]:
    return [i for i, a in enumerate(p["neg_area"]) if a >= USABLE]


def f2(p: dict[str, list[float]]) -> float:
    return ft.selection_score(p, avg.THRESHOLD, avg.BETA)["score"]


def line(name: str, p: dict[str, list[float]]) -> str:
    return f"  {name:32s} {f2(p):7.4f} {np.mean(p['val_iou']):7.4f} {len(lost(p)):5d} {len(masked(p)):7d}"


def deltas(label: str, d: dict[int, float], short: list[int]) -> str:
    v, full = list(d.values()), [x for s, x in d.items() if s not in short]
    return (f"  {label:16s} " + "  ".join(f"s{s}{'*' if s in short else ''} {x:+.4f}" for s, x in d.items())
            + f"   mean {np.mean(v):+.4f}, range {min(v):+.4f} to {max(v):+.4f}; full runs alone {np.mean(full):+.4f}")


def report(out: Path) -> list[str]:
    runs = {r: avg.photos_of(r) for r in avg.RUNS}
    ids = runs[avg.RUNS[0]]["ids"]
    got, half = photos_by_model(out, ids), avg.validation_halves(ids)
    kept = {r: avg.best_epochs(p["epochs"], 1)[0] for r, p in runs.items()}
    name = {r: f"{r}_e{e:02d}" for r, e in kept.items()}
    head = f"  {'model':32s} {'F2':>7s} {'IoU':>7s} {'lost':>5s} {'masked':>7s}"
    v8 = got[avg.START]
    lines = ["ML-48: averaged mask decoders on ML-47's validation photos, 242 with beans and 102 without. Nothing chosen.",
             "F2 at 1%, beta 2 (ML-47 D21). lost: no usable mask (under 1.745%) or IoU under 0.5; masked: 1.745% or more.",
             "* a run that stopped early (seeds 42 and 123 refined, 42 fresh).", "", "== Checks =="]
    ok = (len(lost(v8)), len(masked(v8))) == (V8["lost"], V8["masked"]) and abs(np.mean(v8["val_iou"]) - V8["iou"]) < 5e-4
    lines.append(f"  xl0_v8: IoU {np.mean(v8['val_iou']):.4f}, {len(lost(v8))} lost, {len(masked(v8))} masked: "
                 + ("as known" if ok else f"NOT the known {V8}"))
    for r in avg.RUNS:
        was = next(e for e in runs[r]["epochs"] if e["epoch"] == kept[r])
        lines.append(f"  {name[r]}: F2 {f2(got[name[r]]):.4f}, its run's photo results give {f2(was):.4f}"
                     + ("" if abs(f2(got[name[r]]) - f2(was)) < 5e-4 else "  DIFFERS"))

    lines += ["", "== The last ten epochs of each run, from its photo results ==",
              f"  {'run':14s} {'epochs':>6s} {'kept':>5s} {'F2, last ten':>16s} {'lost':>6s} {'masked':>7s}"]
    for r in avg.RUNS:
        t = runs[r]["epochs"][-10:]
        s, lo, ma = [f2(e) for e in t], [len(lost(e)) for e in t], [len(masked(e)) for e in t]
        lines.append(f"  {r:14s} {runs[r]['epochs'][-1]['epoch']:6d} {kept[r]:5d}  {min(s):.4f} - {max(s):.4f} "
                     f"{f'{min(lo)}-{max(lo)}':>6s} {f'{min(ma)}-{max(ma)}':>7s}")

    lines += ["", "== Inside a run (D2); pred5 is a reference, not a candidate (D7) ==", head, line(avg.START, v8)]
    for r in avg.RUNS:
        lines += [line(f"{name[r]} kept", got[name[r]]), *(line(f"{x}_{r}", got[f"{x}_{r}"]) for x in (*INSIDE, "pred5"))]
    for side in avg.PREFIX:
        short = [s for d, s in avg.SHORT if d == side]
        lines.append(f"  {side}, F2 minus the kept epoch's")
        lines += [deltas(f"  {x}", {s: f2(got[f"{x}_{avg.run_name(side, s)}"]) - f2(got[name[avg.run_name(side, s)]])
                                    for s in avg.SEEDS}, short) for x in (*INSIDE, "pred5")]

    lines += ["", "== Chosen on one half of the photos, scored on the other (R1): F2, mean of both ways ==",
              f"  {'run':14s} {'kept epoch':>10s} {'best5':>7s} {'last10':>7s} {'half2':>7s}"]
    table = []
    for r in avg.RUNS:
        v = []
        for h, other in (("A", "B"), ("B", "A")):
            e = avg.best_epochs(runs[r]["epochs"], 1, half[h])[0]
            models = [next(x for x in runs[r]["epochs"] if x["epoch"] == e), got[f"best{h}_{r}"], got[f"last10_{r}"], got[f"half2_{r}"]]
            v.append([f2(avg.part(m, half[other])) for m in models])
        table.append(np.mean(v, 0))
        lines.append(f"  {r:14s} {table[-1][0]:10.4f} " + " ".join(f"{x:7.4f}" for x in table[-1][1:]))
    m = np.mean(table, 0)
    lines += [f"  {'mean':14s} {m[0]:10.4f} " + " ".join(f"{x:7.4f}" for x in m[1:]),
              "  minus the kept epoch: " + ", ".join(f"{n} {np.mean([t[i] - t[0] for t in table]):+.4f} (better in "
              f"{sum(t[i] > t[0] for t in table)} of {len(table)})" for i, n in ((1, "best5"), (2, "last10"), (3, "half2")))]

    lines += ["", "== Midpoints of two runs' kept epochs (R2, D4) ==", f"{head}  minus the worse, the better parent"]
    for side in (*avg.PREFIX, "cross"):
        under = []
        for n in [x for x in got if x.startswith("cross_" if side == "cross" else f"mid_{avg.PREFIX[side]}")]:
            pair = ([avg.run_name(d, int(n.removeprefix("cross_s"))) for d in avg.PREFIX] if side == "cross"
                    else n.removeprefix("mid_").split("+"))
            a, b = sorted(f2(got[name[r]]) for r in pair)
            under.append(f2(got[n]) - a)
            lines.append(f"{line(n, got[n])}  {under[-1]:+.4f} {f2(got[n]) - b:+.4f}")
        what = "a seed's refined and fresh, recorded only" if side == "cross" else side
        verdict = "" if side == "cross" else (f": FAILED, under {FAILED}" if np.mean(under) < FAILED else ": not failed")
        lines.append(f"  {what}: midpoint minus the worse parent, mean {np.mean(under):+.4f}{verdict}")

    lines += ["", "== Between runs (D3), and with one run left out (R3; they share runs, so they spread less than independent models) ==",
              head]
    for side in avg.PREFIX:
        five = [got[name[avg.run_name(side, s)]] for s in avg.SEEDS]
        lines.append(f"  {side}: its five kept epochs, F2 {min(map(f2, five)):.4f} to {max(map(f2, five)):.4f}, mean {np.mean([f2(x) for x in five]):.4f}")
        lines += [line(f"{x}_{side}{t}", got[f"{x}_{side}{t}"]) for x in ("kept5", "half5")
                  for t in ("", *(f"_no{s}" for s in avg.SEEDS))]

    lines += ["", "== Every photo lost or masked: the mask's share of the photo =="]
    for n in [avg.START, *name.values(), *(f"{x}_{r}" for r in avg.RUNS for x in INSIDE),
              *(f"{x}_{side}" for side in avg.PREFIX for x in ("kept5", "half5"))]:
        p = got[n]
        lines += [f"  {n}", *(f"    lost    {p['val_area'][i]:.4f}  IoU {p['val_iou'][i]:.4f}  {ids['val'][i]}" for i in lost(p)),
                  *(f"    masked  {p['neg_area'][i]:.4f}              {ids['neg_select'][i]}" for i in masked(p))]
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["score", "report"])
    ap.add_argument("--out", type=Path, default=avg.OUT)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, help="score: this many photos, for a trial")
    ap.add_argument("--to", type=Path, help="report: also write it here")
    args = ap.parse_args(argv)
    if args.command == "score":
        i, n = map(int, args.shard.split("/"))
        score(args.out, (i, n), args.limit)
        return
    text = "\n".join(report(args.out)) + "\n"
    print(text, end="")
    if args.to:
        args.to.write_text(text)


if __name__ == "__main__":
    main()
