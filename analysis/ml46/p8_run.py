"""ML-46 P8, on yappy: the converted pair on the iGPU by serving's own code, over the inputs p8_inputs.py lists. Only
the networks' raw outputs are kept (p8_compare.py reads them), so the site is down for the inference alone.

    cd /opt/coffee-cv/current && .venv/bin/python <here>/p8_run.py --pair DIR/pair.litert --runtime-dir RT \\
        --photos DIR/photos --patches DIR/patches --out DIR/out

photos/ holds photos.json and the canonical photos as <md5>.jxl; patches/ holds patches.json and patches.bin.
--check: read and decode every input and stop, before the site goes down. --cpu: every graph on XNNPACK in fp32, the
conversion's own check. --limit N: N photos and N patches. Exits 1 if ADR 0020's proof of the GPU fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import imagecodecs  # noqa: E402

from coffeecv import canonical, litert, model_io  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pair", "photos", "patches", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--runtime-dir", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    listed = json.loads((args.photos / "photos.json").read_text())
    photos, meta = listed["photos"][:args.limit], json.loads((args.patches / "patches.json").read_text())
    blob, at, patches = (args.patches / "patches.bin").read_bytes(), 0, []
    for p in meta["patches"][:args.limit]:
        patches.append(blob[at:at + p["bytes"]])
        at += p["bytes"]
    manifest = litert.load_manifest(args.pair)
    if manifest["segmenter"]["decoder_sha256"] != listed["decoder_sha256"]:
        raise SystemExit("the pair's decoder is not the one PyTorch's outputs came from")
    if args.check:
        for p in photos:
            canonical.load_canonical((args.photos / f"{p['md5']}.jxl").read_bytes())
        for data in patches:
            imagecodecs.jpegxl_decode(data)
        print(f"inputs read: {len(photos)} photos, {len(patches)} patches", flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    models = litert.load_models(args.pair, args.runtime_dir, on_cpu=args.cpu)
    load_s, idle0, t1 = time.monotonic() - t0, litert.gpu_idle_ms(), time.monotonic()
    low = []
    for i, p in enumerate(photos):
        rgb = canonical.load_canonical((args.photos / f"{p['md5']}.jxl").read_bytes())
        h, w = rgb.shape[:2]
        models.sam.set_image(model_io.sam_input(rgb, models.sam.image_side)[0])
        box = model_io.sam_box([0, 0, w - 1, h - 1], (h, w), model_io.sam_preprocess_shape(h, w, models.sam.frame))
        low.append(models.sam.decode(box, None, None, True)[0][listed["output"] - 1])
        if i % 20 == 0:
            print(f"photo {i}/{len(photos)} {time.monotonic() - t1:.0f} s", flush=True)
    t2, readouts, b = time.monotonic(), [], models.classifier.batch
    for i in range(0, len(patches), b):
        x = np.stack([model_io.eval_patch(imagecodecs.jpegxl_decode(d), meta["resize"]) for d in patches[i:i + b]])
        n = len(x)
        x = np.concatenate([x, np.zeros((b - n, *x.shape[1:]), np.float32)]) if n < b else x
        readouts.append(models.classifier.readouts(x)[:n])
        if i % (b * 40) == 0:
            print(f"patch {i}/{len(patches)} {time.monotonic() - t2:.0f} s", flush=True)
    t3, idle1 = time.monotonic(), litert.gpu_idle_ms()
    idle = None if idle0 is None or idle1 is None else idle1 - idle0
    proof = None if args.cpu else litert.gpu_proof(litert.gpu_mapped(), idle, (t3 - t1) * 1000)
    np.savez(args.out / "litert.npz", low=np.stack(low), readouts=np.concatenate(readouts))
    record = {"cpu": args.cpu, "load_s": round(load_s, 1), "photos_s": round(t2 - t1, 1),
              "patches_s": round(t3 - t2, 1), "gpu_proof": proof, "reports": models.reports,
              "manifest": models.manifest}
    (args.out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("load_s", "photos_s", "patches_s", "gpu_proof")}), flush=True)
    if proof is not None and not proof["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
