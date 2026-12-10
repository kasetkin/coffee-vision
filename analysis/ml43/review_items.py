"""Ticket ML-43 P1 (D5): the re-cropped photos the owner judges before the xl0_v8 side trains, as items for
coffeecv.review_masks, as analysis/ml19/p6_review_items.py lists new photos and fallbacks.

    python analysis/ml43/review_items.py --before 921303f --out outputs/ml43/review          # P3, after P2's re-crop
    python -m coffeecv.review_masks --items outputs/ml43/review/items.csv --name ml43_xl0v8_crops --canonical

The items, from every segcrop session's segcrop_report.json today, against the same session's crops in the dvc.lock
at --before, read from the DVC cache (--cache, default this repo's):
  - fallback: a D18 fallback today (its mask too small to crop by), always;
  - fallback before: cropped today, a D18 fallback at --before, so no mask to compare;
  - iou below 0.95: the photo's __beanmask.png today against its __beanmask.png at --before, each placed in the frame
    at its report's box ([x0, y0, w, h]), intersect over union below ML-40 D6's 0.95. These are the D4 crops' masks,
    which drop up to 5% of the beans at the box's edges; two reports with the same full-frame mask_sha256 are the
    same mask, IoU 1.0, and are not read;
  - new: no crop of that (session, class folder, file) at --before. A photo renamed since is new too (no
    strip-manifest lookup, as p6_review_items.py has: nothing has been renamed since 921303f).
Photos already in labels/ml3/pool_exclude.csv are left out (the 64 exclusions kept, D5). Each item records its IoU
(blank where a side has no mask) and why it is listed. Its mask is the segmenter's full-frame mask on the canonical
photo, as the segcrop stage made it (params.yaml's segmenter, the stage's 4 threads, which change mask bits),
checked against the mask_sha256 the stage recorded; its path is the original's, shown canonical by --canonical.
Writes only under --out (gitignored: the masks are of DVC photos). Declines go to labels/ml3/pool_exclude.csv (P3).

Tests: tests/test_ml43_review_items.py.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from coffeecv.merge_rig import read_exclusions  # noqa: E402
from coffeecv.seg_review import mask_iou  # noqa: E402
from coffeecv.segment_beans import mask_sha256  # noqa: E402

CACHE = REPO / ".dvc" / "cache" / "files" / "md5"
SEGCROPPED = REPO / "data" / "segcropped"
EXCLUDE = REPO / "labels" / "ml3" / "pool_exclude.csv"
DIFFER = 0.95          # ML-40 D6 (c), ticket ML-43 D5: masks below this IoU are shown to the owner
MASK_SUFFIX = "__beanmask.png"


def lock_at(rev: str) -> dict:
    """dvc.lock as committed at `rev`."""
    return yaml.safe_load(subprocess.run(["git", "show", f"{rev}:dvc.lock"], cwd=REPO, check=True,
                                         capture_output=True, text=True).stdout)


def cached(cache: Path, md5: str) -> bytes:
    path = cache / md5[:2] / md5[2:]
    if not path.is_file():
        raise SystemExit(f"{md5} is not in the DVC cache at {cache}: `dvc fetch` it first (docs/agents/dvc.md)")
    return path.read_bytes()


def read_mask(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data))) > 0


class Before:
    """The segcrop sessions' reports and masks at a dvc.lock, read from the cache on demand."""

    def __init__(self, lock: dict, cache: Path):
        self.cache = cache
        self.files: dict[str, dict[str, str]] = {}          # session -> {relpath: md5}
        for name, stage in lock["stages"].items():
            if name.startswith("segcrop@"):
                listing = json.loads(cached(cache, stage["outs"][0]["md5"]))
                self.files[name.split("@", 1)[1]] = {e["relpath"]: e["md5"] for e in listing}
        self.reports: dict[tuple[str, str, str], dict] = {}
        for session, files in self.files.items():
            for rel, md5 in files.items():
                if rel.endswith("/segcrop_report.json"):
                    cls = Path(rel).parent.name
                    for r in json.loads(cached(cache, md5)):
                        self.reports[(session, cls, r["file"])] = r

    def mask(self, session: str, cls: str, file: str) -> np.ndarray:
        return read_mask(cached(self.cache, self.files[session][f"{cls}/{Path(file).stem}{MASK_SUFFIX}"]))


def frame_iou(box_a: list[int], mask_a: np.ndarray, box_b: list[int], mask_b: np.ndarray) -> float:
    """IoU of two crop-aligned masks, each placed in the frame at its box [x0, y0, w, h]."""
    for box, m in ((box_a, mask_a), (box_b, mask_b)):
        if m.shape != (box[3], box[2]):
            raise ValueError(f"a mask of shape {m.shape} does not fit its box {box}")
    x0, y0 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
    x1 = max(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y1 = max(box_a[1] + box_a[3], box_b[1] + box_b[3])
    planes = []
    for (bx, by, bw, bh), m in ((box_a, mask_a), (box_b, mask_b)):
        p = np.zeros((y1 - y0, x1 - x0), bool)
        p[by - y0:by - y0 + bh, bx - x0:bx - x0 + bw] = m
        planes.append(p)
    return mask_iou(*planes)


def select(segcropped: Path, lock: dict, cache: Path, excluded: set[tuple[str, str, str]]) -> list[dict]:
    """D5's items: {session, class_folder, file, report (today's), why, iou (None where a side has no mask)}."""
    before = Before(lock, cache)
    picked = []
    for rep in sorted(segcropped.glob("*/class_*/segcrop_report.json")):
        session, cls = rep.parent.parent.name, rep.parent.name
        if session == "pool":
            continue
        for r in json.loads(rep.read_text()):
            key = (session, cls, r["file"])
            if key in excluded:
                continue
            old = before.reports.get(key)
            iou = None
            if old is None:
                why = "new"
            elif r["fallback"]:
                why = "fallback"
            elif old["fallback"]:
                why = "fallback before"
            elif old["mask_sha256"] == r["mask_sha256"]:
                continue
            else:
                iou = frame_iou(old["box"], before.mask(*key), r["box"],
                                read_mask((rep.parent / f"{Path(r['file']).stem}{MASK_SUFFIX}").read_bytes()))
                if iou >= DIFFER:
                    continue
                why = f"iou below {DIFFER}"
            picked.append({"session": session, "class_folder": cls, "file": r["file"], "report": r,
                           "mask_sha256": r["mask_sha256"], "why": why, "iou": iou})
    return picked


def write_items(picked: list[dict], out: Path, full_mask: Callable[[dict], np.ndarray]) -> Path:
    """Each item's full-frame mask (`full_mask(item)`, checked against its recorded mask_sha256) to out/masks/,
    and out/items.csv for coffeecv.review_masks."""
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, it in enumerate(picked, 1):
        photo = Path("dataset") / it["session"] / it["class_folder"] / it["file"]
        full = full_mask(it).astype(bool)
        if mask_sha256(full) != it["mask_sha256"]:
            raise SystemExit(f"{photo}: the segmenter's mask is not the one segcrop recorded")
        item = f"{n:03d}__{it['session']}__{it['class_folder'].split('__')[0]}__{photo.stem}"
        mask = out / "masks" / f"{item}.png"
        Image.fromarray(full.astype(np.uint8) * 255).save(mask)
        rows.append({"item": item, "path": str(photo),
                     "mask": str(mask.relative_to(REPO)) if mask.is_relative_to(REPO) else str(mask),
                     "mask_sha256": it["mask_sha256"], "why": it["why"],
                     "iou": "" if it["iou"] is None else f"{it['iou']:.4f}", "fallback": it["report"]["fallback"],
                     "area_frac": round(it["report"]["mask_area_frac"], 4)})
        print(f"  {item}: {it['why']}" + ("" if it["iou"] is None else f" ({it['iou']:.4f})"), flush=True)
    with open(out / "items.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["item", "path", "mask", "mask_sha256", "why", "iou", "fallback",
                                           "area_frac"])
        wr.writeheader()
        wr.writerows(rows)
    return out / "items.csv"


def segmenter_mask() -> Callable[[dict], np.ndarray]:
    """The segcrop stage's full-frame mask of an item's canonical photo, with params.yaml's segmenter at 4 threads."""
    import torch

    from coffeecv.config import RunConfig
    from coffeecv.segcrop_session import crop_photo
    from coffeecv.segment_beans import BeanSegmenter, seg_params

    torch.set_num_threads(4)
    seg = BeanSegmenter(seg_params(RunConfig.from_params_yaml()))
    return lambda it: crop_photo(REPO / it["report"]["canonical"], seg).photo_mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True, help="the git revision whose dvc.lock is before the re-crop (921303f)")
    ap.add_argument("--out", type=Path, required=True, help="where items.csv and masks/ go (under outputs/)")
    ap.add_argument("--cache", type=Path, default=CACHE, help=f"the DVC cache's files/md5 (default {CACHE})")
    args = ap.parse_args(argv)
    picked = select(SEGCROPPED, lock_at(args.before), args.cache, read_exclusions(EXCLUDE))
    counts = Counter(it["why"] for it in picked)
    print(f"{len(picked)} items: " + ", ".join(f"{n} {why}" for why, n in sorted(counts.items())), flush=True)
    if not picked:
        return 0
    dst = write_items(picked, args.out.resolve(), segmenter_mask())
    print(f"{len(picked)} items -> {dst.relative_to(REPO) if dst.is_relative_to(REPO) else dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
