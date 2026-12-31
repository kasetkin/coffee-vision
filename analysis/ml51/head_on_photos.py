"""Ticket ML-51 P1: a shipped head's answers on named pool photos, on the pool's own crops.

    python analysis/ml51/head_on_photos.py --checkpoint models/dino3b16_segxl0v8_s123.pt --photos LIST --out OUT.csv
    python analysis/ml51/head_on_photos.py --report OUT.csv [OUT2.csv ...]

LIST holds one `dataset/<session>/<class folder>/<file>` per line. Each photo's crop and bean mask are the ones in
data/segcropped/pool (params.yaml's segmenter made them), never segmented again, so every head is read on the same
crops. From there on it is serving's path: infer.classify_segmented, 40 patches at the seed key [42, 0] every photo
of the site gets, their probabilities averaged, the checkpoint's own OOD probe, its card's withheld classes. It
differs from the site in the crop (the store's canonical photo, not the front's) and in running PyTorch.

Columns: the true country, `top` (the raw top class, before any withholding), its share, the second class, the true
country's share, `answer` (what a visitor would be told; empty when withheld or refused), the verdict, the probe's
score. Tests: tests/test_ml51_head_on_photos.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from coffeecv import crop_io, infer  # noqa: E402
from coffeecv.dataset import load_bean_mask  # noqa: E402

POOL = REPO / "data" / "segcropped" / "pool"
FIELDS = ["photo", "true", "top", "share", "second", "true_share", "answer", "verdict", "probe"]


def find(pool: Path, photos: list[str]) -> list[Path]:
    """Each photo's crop in the pool, by its class id and stem: the pool holds a class under one folder name, whatever
    the photo's session calls it (class 013's Sul de Minas photos are in class_013__Brazil_Decaff)."""
    folder = {d.name.split("__")[0]: d for d in pool.glob("class_*")}
    out = [folder.get(Path(p).parent.name.split("__")[0], pool) / crop_io.crop_name(Path(p).stem) for p in photos]
    missing = [p for p, c in zip(photos, out) if not c.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photos are not in the pool: {missing[:3]}")
    return out


def pool_photo(crop: Path) -> infer.SegmentedPhoto:
    """A pool crop as serving holds a photo it has just segmented."""
    rgb = crop_io.load_crop(crop)
    mask = load_bean_mask(crop, rgb.shape[:2])
    return infer.SegmentedPhoto(rgb, rgb, mask, mask, None, {"seg_fallback": mask is None},
                                {"decode": None, "crop_detect": None})


def row(photo: str, true: str, entry: dict, withheld: frozenset[str]) -> dict:
    """One photo's line, from classify_segmented's entry made with nothing withheld."""
    ranked = entry.get("ranked") or []
    if not ranked:
        return dict.fromkeys(FIELDS, "") | {"photo": photo, "true": true, "verdict": entry["verdict"]}
    top = ranked[0][0]
    told = entry["verdict"] in ("predicted", "UNGUARDED") and top not in withheld
    return {"photo": photo, "true": true, "top": top, "share": f"{ranked[0][2]:.4f}", "second": ranked[1][0],
            "true_share": f"{ {c: p for c, _, p in ranked}[true]:.4f}", "answer": top if told else "",
            "verdict": entry["verdict"], "probe": (entry.get("ood") or {}).get("probe", "")}


def report(rows: list[dict]) -> str:
    """Per country: photos, raw top class right, answered right, no answer, and what the wrong tops were."""
    out = [f"{'country':12s} {'photos':>6s} {'top right':>9s} {'answered right':>14s} {'no answer':>9s}  wrong top classes"]
    for c in [*sorted({r["true"] for r in rows}), "all"]:
        rs = [r for r in rows if c in ("all", r["true"])]
        wrong = Counter(r["top"] or "none" for r in rs if r["top"] != r["true"])
        out.append(f"{c:12s} {len(rs):6d} {sum(r['top'] == r['true'] for r in rs):9d} "
                   f"{sum(r['answer'] == r['true'] for r in rs):14d} {sum(not r['answer'] for r in rs):9d}  "
                   + ", ".join(f"{k} {n}" for k, n in wrong.most_common()))
    return "\n".join(out)


def measure(checkpoint: Path, photos: list[str], out: Path, threads: int) -> None:
    import torch

    from coffeecv.class_list import load_classes
    torch.set_num_threads(threads)
    crops = find(POOL, photos)
    cfg, _ = infer.config_for_checkpoint(checkpoint, None)
    classes = load_classes(REPO / cfg.classes_file)
    ids, labels = list(classes.keys), dict(classes.labels)
    clf = infer.TorchClassifier(*infer.load_model(checkpoint, cfg.model_name, len(ids)))
    withheld = infer.withheld_classes_for(checkpoint, ids)
    ref = infer.load_ood_reference(checkpoint, clf.embedding_dim)
    probe = infer.load_ood_probe(checkpoint, None, clf.embedding_dim)
    tta = infer.inference_tta_for(checkpoint, cfg.model_name)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for photo, crop in zip(photos, crops):
            entry = infer.classify_segmented(pool_photo(crop), cfg, ids, labels, clf, ref, seed_key=[42, 0],
                                             tta=tta, probe=probe)
            wr.writerow(row(photo, classes.key_of(crop.parent.name.split("__")[0].removeprefix("class_")), entry, withheld))
            f.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--photos", type=Path, help="one dataset/ path per line")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--report", type=Path, nargs="+", help="print the table of these files and exit")
    a = ap.parse_args(argv)
    if a.report:
        rows = [r for p in a.report for r in csv.DictReader(p.read_text().splitlines())]
        print(report(rows))
        return 0
    if not (a.checkpoint and a.photos and a.out):
        ap.error("--checkpoint, --photos and --out go together")
    measure(a.checkpoint, [x for x in a.photos.read_text().splitlines() if x.strip()], a.out, a.threads)
    return 0


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    sys.exit(main())
