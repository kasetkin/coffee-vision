"""ML-46 P8: a pair of trained models as serving's LiteRT files, without shipping them. The conversion is
export_litert's own; the pair gets the card `--ship` would give it, in a scratch folder.

    CV=convert/.venv/bin/python   # convert/pyproject.toml's header
    $CV -m analysis.ml46.p8_convert convert --run RUN_DIR --decoder models/seg/xl0_v9_s42.pt --out outputs/ml46_p8/pair
    python -m analysis.ml46.p8_convert manifest --out outputs/ml46_p8/pair [--run RUN_DIR]

convert    pair.pt (the run's head), pair.json, and the three graphs in pair.litert/.
manifest   the head as head.npz and manifest.json. --run: the head of another run, on the same graphs: only the head
           differs, since DINOv3 is frozen and the decoder is the pair's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import torch

from coffeecv.config import REPO_ROOT
from coffeecv.repo_files import sha256_file

PROFILE = "gpu_split"               # yappy's (ADR 0019)


def take(run: Path, decoder: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in json.loads((run / "config.json").read_text()).items() if k not in ("dino", "env")}
    config |= {"seg_decoder": decoder, "seg_decoder_sha256": sha256_file(REPO_ROOT / decoder)}
    shutil.copy2(run / "model.pt", out / "pair.pt")
    shutil.copy2(REPO_ROOT / config["classes_file"], out / "pair.classes.txt")
    (out / "pair.json").write_text(json.dumps({"name": "pair.pt", "training_config": config}, indent=1) + "\n")


def manifest(out: Path) -> None:
    from coffeecv import litert
    from coffeecv.export_litert import GRAPH_FILES, PROFILES
    folder, ck = out / "pair.litert", torch.load(out / "pair.pt", map_location="cpu", weights_only=True)
    cfg = json.loads((out / "pair.json").read_text())["training_config"]
    record = json.loads((folder / "convert.json").read_text())
    litert.save_head(folder / "head.npz", ck["head"]["weight"].numpy(), ck["head"]["bias"].numpy())
    graphs = {n: {"file": GRAPH_FILES[n], "accelerator": acc, "precision": prec, "forms": record["forms"][n]}
              for n, (acc, prec) in PROFILES[PROFILE].items()}
    m = litert.write_manifest(
        folder, graphs, {"file": "head.npz", "readout": ck["readout"]},
        hashlib.sha256((out / "pair.pt").read_bytes()).hexdigest(),
        {"weights_sha256": cfg["seg_weights_sha256"], "decoder_sha256": cfg["seg_decoder_sha256"]},
        {"name": ck["backbone"], "weights_sha256": ck["weights_sha256"]},
        {"torch": record["torch"], "litert_torch": record["litert_torch"], "ai_edge_litert": version("ai-edge-litert"),
         "profile": PROFILE})
    print({n: g["sha256"][:12] for n, g in m["graphs"].items()}, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["convert", "manifest"])
    ap.add_argument("--run", type=Path)
    ap.add_argument("--decoder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.what == "convert":
        from coffeecv.export_litert import convert
        take(args.run, args.decoder, out)
        convert(out / "pair.pt", PROFILE)
        return
    if args.run is not None:
        decoder = json.loads((out / "pair.json").read_text())["training_config"]["seg_decoder"]
        take(args.run, decoder, out)
    manifest(out)


if __name__ == "__main__":
    main()
