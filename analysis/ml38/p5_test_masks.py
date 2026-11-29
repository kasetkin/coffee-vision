"""ML-38 P5: D6's check on seg_ml19_predict@xl0_v7r_s123's earlier test masks, rebuilt in full by P4 (D4).

    python analysis/ml38/p5_test_masks.py [--base 88e5b49]    # -> analysis/ml38/p5_report.txt

before  the stage's masks as dvc.lock at --base records them (the ticket's base): its output's .dir listing and each
        object read from the DVC cache, nothing checked out. index.csv names each mask's photo.
after   the stage's output in the workspace, as P4 left it (data/seg_masks_ml19/xl0_v7r_s123), its listing checked
        against today's dvc.lock first.

The earlier masks are the ones in both index.csv files; the new photos' masks have no "before" and are only counted.

Per mask: IoU of after against before (two empty masks: 1) and both area shares. Per camera (the original's EXIF
Model, by exiftool; negatives and internet photos apart): the count, the least IoU, the median, and every mask under 0.99.

D6, as D9 leaves it: a new ML ticket if any mask's IoU against its earlier mask is under 0.8. D6's other test, the
test set's mean IoU against ground truth, was dropped by the owner (D9): no label pass, pass17 (D8) included, labels
the test split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
STAGE = "seg_ml19_predict@xl0_v7r_s123"
OUT_DIR = REPO / "data" / "seg_masks_ml19" / "xl0_v7r_s123"
CACHE = REPO / ".dvc" / "cache" / "files" / "md5"
REPORT = Path(__file__).with_name("p5_report.txt")
D6_MASK_IOU = 0.8
NOTE_IOU = 0.99


def obj(md5: str) -> Path:
    return CACHE / md5[:2] / md5[2:]


def stage_listing(lock: dict) -> dict[str, str]:
    """relpath -> md5 of the stage's one output, from its .dir object in the cache."""
    (out,) = lock["stages"][STAGE]["outs"]
    return {e["relpath"]: e["md5"] for e in json.loads(obj(out["md5"]).read_text())}


def read_index(data: bytes) -> dict[str, dict]:
    return {r["id"]: r for r in csv.DictReader(io.StringIO(data.decode()))}


def read_mask(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data))) > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.count_nonzero(a | b)
    return 1.0 if u == 0 else float(np.count_nonzero(a & b) / u)


def cameras(rows: list[dict]) -> dict[str, str]:
    """Each photo's camera group: its EXIF Model as exiftool reads it (every format the dataset takes: HEIC, CR3,
    JPEG XL, DNG), negatives and internet photos apart. A photo exiftool lists no Model for is "no EXIF model"; one
    it cannot read at all, "UNREADABLE", so a missing file shows in the table."""
    group = {r["path"]: "negative" if r["source"] == "negative" else "internet" for r in rows
             if r["source"] in ("negative", "internet_positive")}
    rest = sorted({r["path"] for r in rows} - set(group))
    out = subprocess.run(["exiftool", "-j", "-q", "-q", "-Model", *rest], cwd=REPO, capture_output=True, text=True)
    read = {d["SourceFile"]: str(d.get("Model", "")).strip() for d in json.loads(out.stdout or "[]")}
    for p in rest:
        group[p] = "UNREADABLE" if p not in read else (read[p] or "no EXIF model")
    return group


def sides(base: str) -> tuple[dict, dict, dict, dict]:
    """(index before, index after, listing before, listing after)."""
    lock_before = yaml.safe_load(subprocess.run(["git", "show", f"{base}:dvc.lock"], cwd=REPO, check=True,
                                                capture_output=True, text=True).stdout)
    before = stage_listing(lock_before)
    after = stage_listing(yaml.safe_load((REPO / "dvc.lock").read_text()))
    for rel, md5 in after.items():          # the workspace is the output dvc.lock records
        got = hashlib.md5((OUT_DIR / rel).read_bytes()).hexdigest()
        if got != md5:
            raise SystemExit(f"{OUT_DIR / rel}: md5 {got}, dvc.lock's {md5}")
    return (read_index(obj(before["index.csv"]).read_bytes()), read_index((OUT_DIR / "index.csv").read_bytes()),
            before, after)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="88e5b49")
    args = ap.parse_args()

    idx_b, idx_a, list_b, list_a = sides(args.base)
    earlier = sorted(set(idx_b) & set(idx_a))
    new = sorted(set(idx_a) - set(idx_b))
    gone = sorted(set(idx_b) - set(idx_a))

    camera = cameras([idx_a[i] for i in earlier])
    rows = []
    for i in earlier:
        name = f"{i}.png"
        mb = read_mask(obj(list_b[name]).read_bytes())
        ma = read_mask((OUT_DIR / name).read_bytes())
        rows.append({"id": i, "camera": camera[idx_a[i]["path"]], "iou": iou(ma, mb), "area_before": float(mb.mean()),
                     "area_after": float(ma.mean()), "identical": list_b[name] == list_a[name]})

    lines = [f"ML-38 P5: {STAGE}'s earlier test masks, dvc.lock at {args.base} (before) against the workspace after "
             f"P4 (after). analysis/ml38/p5_test_masks.py. (D4 names 68992d0: its dvc.lock is {args.base}'s.)", ""]
    lines.append(f"masks before {len(idx_b)}, after {len(idx_a)}: earlier {len(earlier)}, new {len(new)}, "
                 f"gone {len(gone)}")
    same = sum(r["identical"] for r in rows)
    lines.append(f"earlier masks byte-identical: {same} of {len(rows)}, changed {len(rows) - same}")
    ious = [r["iou"] for r in rows]
    lines.append(f"IoU after against before: least {min(ious):.4f}, median {statistics.median(ious):.4f}, "
                 f"under {NOTE_IOU}: {sum(x < NOTE_IOU for x in ious)}, under {D6_MASK_IOU}: "
                 f"{sum(x < D6_MASK_IOU for x in ious)}")
    flips = [r for r in rows if (r["area_before"] == 0) != (r["area_after"] == 0)]
    lines.append(f"empty masks: before {sum(r['area_before'] == 0 for r in rows)}, after "
                 f"{sum(r['area_after'] == 0 for r in rows)}; flipped {len(flips)}")
    lines += ["", f"{'camera':<28}{'masks':>6}{'least':>9}{'median':>9}{'<0.99':>7}"]
    by = defaultdict(list)
    for r in rows:
        by[r["camera"]].append(r)
    for cam in sorted(by):
        v = [r["iou"] for r in by[cam]]
        lines.append(f"{cam:<28}{len(v):>6}{min(v):>9.4f}{statistics.median(v):>9.4f}"
                     f"{sum(x < NOTE_IOU for x in v):>7}")
    low = sorted((r for r in rows if r["iou"] < NOTE_IOU), key=lambda r: r["iou"])
    if low:
        lines += ["", f"every earlier mask under {NOTE_IOU} (IoU, area before -> after):"]
        lines += [f"  {r['iou']:.4f}  {r['area_before']:.4f} -> {r['area_after']:.4f}  {r['camera']}  {r['id']}"
                  for r in low]
    for r in flips:
        lines.append(f"  empty flip: {r['area_before']:.4f} -> {r['area_after']:.4f}  {r['id']}")

    worst = min(ious)
    crossed = worst < D6_MASK_IOU
    lines += ["", f"D6 (as D9 leaves it): per-mask bound {D6_MASK_IOU}: least IoU {worst:.4f}, "
                  f"{'CROSSED: a ticket is opened' if crossed else 'not crossed: no ticket'}.",
              "D6's ground-truth test dropped (D9): no label pass labels the test split."]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
