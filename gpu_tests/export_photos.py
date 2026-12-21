"""Export real training photos for gpu_tests/xl0_bench.py: PNG photo + mask pairs at XL0's 1024 frame.

Runs in the main project's environment (it reads the canonical store through coffeecv), once; the PNGs then travel
to any GPU's test environment, which needs no coffeecv. Only accepted positives of the training split are taken,
never a test photo (coffeecv.seg_finetune.label_rows refuses a session that holds one, ML-40 R2), and the files hold
pixels only: no EXIF, GPS or ICC. They are written under outputs/ (gitignored), never committed.

Each photo is read as the fine-tune reads it (seg_finetune.load_pair), resized to the frame with its long side at
1024 (8-bit INTER_AREA: a test, not the fine-tune's float resize) and padded at the bottom and right to 1024 x 1024
with black; its mask is 1 bean, 0 not, 255 on the padding (seg_finetune.label_in_frame). manifest.json lists each
pair with its prompt box, the whole-image box in SAM's prompt frame (seg_finetune.whole_box).

    python -m gpu_tests.export_photos --labels pass18 --n 220
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from coffeecv.config import REPO_ROOT
from coffeecv.seg_finetune import frame_size, label_in_frame, label_rows, load_pair, whole_box

SIDE = 1024


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True, help="the labelling session, data/ml5_labels/<session>")
    ap.add_argument("--n", type=int, required=True, help="photos to export (the bench takes train, then val, from them)")
    ap.add_argument("--seed", type=int, default=0, help="which photos: a seeded draw from the session's train positives")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "gpu_tests" / "photos")
    args = ap.parse_args(argv)

    rows = [r for r in label_rows(args.labels) if r["role"] == "train"]
    if args.n > len(rows):
        ap.error(f"--n {args.n}: session {args.labels} has {len(rows)} training positives")
    pick = sorted(np.random.default_rng(args.seed).choice(len(rows), size=args.n, replace=False))
    args.out.mkdir(parents=True, exist_ok=True)
    items = []
    for j, i in enumerate(pick):
        r = rows[i]
        rgb, mask = load_pair(r)
        h, w = frame_size(*rgb.shape[:2], SIDE)
        frame = np.zeros((SIDE, SIDE, 3), np.uint8)
        frame[:h, :w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        label = label_in_frame(mask, SIDE)
        name = f"{j:04d}"
        Image.fromarray(frame).save(args.out / f"{name}.png")      # a fresh array: no metadata to carry over
        Image.fromarray(label).save(args.out / f"{name}_mask.png")
        items.append({"photo": f"{name}.png", "mask": f"{name}_mask.png", "size": [h, w],
                      "box": [round(float(v), 3) for v in whole_box(*rgb.shape[:2])]})
        print(f"{name}: {h} x {w}", flush=True)
    manifest = {"labels": args.labels, "seed": args.seed, "side": SIDE, "items": items}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(items)} pairs to {args.out}")


if __name__ == "__main__":
    main()
