"""ML-47 D16 for the runs from before it: each validation photo's result at every saved epoch, without training again.

    python -m analysis.ml47.photos_of_saved_epochs score xl0_v10r_s42 xl0_v10_s42 --epochs DIR --rows DIR --shard 0/3
    python -m analysis.ml47.photos_of_saved_epochs write xl0_v10r_s42 xl0_v10_s42 --epochs DIR --rows DIR --cards DIR

score: each photo is encoded once, on the CPU, and decoded by every epoch in <epochs>/<run>/epoch_NN.pt and by epoch 0,
the run's start, through seg_finetune.evaluate itself. Run again, it goes on where it stopped. write: puts the shards
together as models/seg/<run>_photos.json, once D8's score made from them is the card's at every epoch within TOLERANCE
(the training encoded on the card, whose bits differ a little from the CPU's); any other epoch is listed and nothing is
written.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from coffeecv import seg_finetune as ft
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.sam_loader import build_sam

LABELS, THREADS = "pass20", 4
OLD_THRESHOLD = 0.083        # D8's: a negative is right under it
TOLERANCE = 0.001            # of the mean IoU; the negatives right must agree exactly


def start_of(run: str) -> Path | None:
    return REPO_ROOT / "models/seg/xl0_v8.pt" if run.startswith("xl0_v10r_") else None


def epochs_of(run: str, root: Path) -> list[int]:
    got = sorted(int(f.stem.split("_")[1]) for f in (root / run).glob("epoch_*.pt"))
    if not got or got != list(range(1, len(got) + 1)):
        raise SystemExit(f"{root / run}: epochs {got}, not 1 to n")
    return got


def score(runs: list[str], root: Path, out: Path, shard: tuple[int, int], limit: int | None) -> None:
    torch.set_num_threads(THREADS)
    cfg = RunConfig.from_params_yaml()
    p = ft.FtParams.from_config(cfg)
    predictor, wsha = build_sam(p.weights)
    model = predictor.model
    states = {}
    pretrained = {n: t.clone() for n, t in model.mask_decoder.state_dict().items()}
    for run in runs:
        files = {0: start_of(run), **{e: root / run / f"epoch_{e:02d}.pt" for e in epochs_of(run, root)}}
        for e, f in files.items():
            if f is None:
                states[f"{run}:{e}"] = pretrained
                continue
            ck = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
            if ck["base_weights_sha256"] != wsha or ck["output"] != cfg.seg_mask_select or ck["prompt"] != cfg.seg_prompt:
                raise SystemExit(f"{f}: other base weights, output or prompt")
            states[f"{run}:{e}"] = ck["mask_decoder"]
    k, encoder = ft.output_index(cfg.seg_mask_select), ft.Encoder(model, p.weights, wsha)
    model.mask_decoder.eval()
    rows = [r for r in ft.label_rows(LABELS) if r["role"] in ft.SELECT_ROLES]
    if limit is not None:
        rows = [r for role in ft.SELECT_ROLES for r in [x for x in rows if x["role"] == role][:limit]]
    rows = rows[shard[0]::shard[1]]
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"photos_{shard[0]}of{shard[1]}.jsonl"
    done = {json.loads(line)["id"] for line in file.read_text().splitlines()} if file.exists() else set()
    t0 = time.perf_counter()
    with file.open("a") as f, torch.no_grad():
        for n, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            rgb, mask = ft.load_pair(r)
            item = (encoder.photo(rgb), torch.from_numpy(ft.label_in_frame(mask, encoder.side)),
                    torch.from_numpy(ft.whole_box(*rgb.shape[:2]))[None])
            bean = r["role"] == "val"
            one = SimpleNamespace(val=[item] if bean else [], neg=[] if bean else [item])
            got = {}
            for name, state in states.items():
                model.mask_decoder.load_state_dict(state)
                e = ft.evaluate(model, one, k)
                got[name] = [e["val_area"][0], e["val_iou"][0]] if bean else [e["neg_area"][0]]
            f.write(json.dumps({"id": r["id"], "role": r["role"], "epochs": got}) + "\n")
            f.flush()
            print(f"shard {shard[0]}: {n}/{len(rows)}  {time.perf_counter() - t0:.0f} s", flush=True)
    encoder.close()


def write(runs: list[str], root: Path, out: Path, cards: Path) -> None:
    got = {}
    for file in sorted(out.glob("photos_*.jsonl")):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            got[r["id"]] = r["epochs"]
    ids = {role: [r["id"] for r in ft.label_rows(LABELS) if r["role"] == role] for role in ft.SELECT_ROLES}
    missing = {i for v in ids.values() for i in v} - set(got)
    if missing:
        raise SystemExit(f"{len(missing)} photos not scored")
    for run in runs:
        history = json.loads((cards / f"{run}.json").read_text())["history"]
        epochs = [{"epoch": e, "val_area": [got[i][f"{run}:{e}"][0] for i in ids["val"]],
                   "val_iou": [got[i][f"{run}:{e}"][1] for i in ids["val"]],
                   "neg_area": [got[i][f"{run}:{e}"][0] for i in ids["neg_select"]]} for e in [0, *epochs_of(run, root)]]
        if len(epochs) != len(history):
            raise SystemExit(f"{run}: {len(epochs)} epochs, the card has {len(history)}")
        apart = [(abs(float(np.mean(e["val_iou"])) - h["val_miou"]),
                  sum(a < OLD_THRESHOLD for a in e["neg_area"]) - round(h["neg_select_empty"] * len(ids["neg_select"])))
                 for e, h in zip(epochs, history)]
        bad = [(e["epoch"], *a) for e, a in zip(epochs, apart) if a[0] > TOLERANCE or a[1]]
        print(f"{run}: {len(epochs)} epochs; largest mean-IoU difference from the card {max(a[0] for a in apart):.6f}; "
              f"epochs off (epoch, IoU, negatives): {bad or 'none'}")
        if not bad:
            ft.photos_file(ft.MODEL_DIR / f"{run}.pt").write_text(ft.photos_json({"ids": ids, "epochs": epochs}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["score", "write"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--epochs", type=Path, required=True, help="the folder of the runs' epoch folders")
    ap.add_argument("--rows", type=Path, required=True, help="where score puts its shards")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--cards", type=Path, default=ft.MODEL_DIR)
    ap.add_argument("--limit", type=int, help="score: this many photos of each role, for a trial")
    args = ap.parse_args()
    if args.command == "score":
        i, n = map(int, args.shard.split("/"))
        score(args.runs, args.epochs, args.rows, (i, n), args.limit)
    else:
        write(args.runs, args.epochs, args.rows, args.cards)


if __name__ == "__main__":
    main()
