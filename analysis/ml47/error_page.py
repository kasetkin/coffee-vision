"""ML-47 P4: a page for the owner with every photo a model lost or masked, all the models' masks drawn on it.

    python -m analysis.ml47.error_page draw --scores outputs/ml47_scores --out outputs/ml47_errors --shard 0/2
    python -m analysis.ml47.error_page page --scores outputs/ml47_scores --out outputs/ml47_errors

draw: the masks made again (score_segmenters keeps only the test split's), each checked against its hash in the scores.
page: <out>/index.html, one row a photo, the wrong masks framed. It shows the owner's photos: it stays out of git.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion

from analysis.ml47 import score_segmenters as sc
from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.seg_dataset import photo_id
from coffeecv.segment_beans import mask_sha256

SIDE = 360


def wrong(scores: Path) -> tuple[list[str], dict[str, dict]]:
    """(models, {photo: its sets, whether it is a negative, and each model's outcome, area and IoU}) of the photos one
    model or more got wrong, most models first."""
    t = RunConfig.from_params_yaml().seg_min_area_frac
    models = list(json.loads((scores / "models.json").read_text()))
    labels = sc.label_index()
    sets = sc.photo_sets(list(sc.SETS), labels)
    out = {}
    for r in sc.rows_of(scores):
        status = labels[r["path"]]["status"] if r["path"] in labels else "accepted"
        if status not in ("accepted", "negative"):
            continue
        what = {m: sc.outcome(r["models"][m], status == "negative", t) for m in models}
        if any(what.values()):
            out[r["path"]] = {"sets": sets[r["path"]], "negative": status == "negative", "models": {
                m: {**{k: r["models"][m][k] for k in ("area", "iou", "mask_sha256")}, "what": what[m]} for m in models}}
    return models, dict(sorted(out.items(), key=lambda kv: (kv[1]["negative"], -sum(bool(x["what"]) for x in kv[1]["models"].values()), kv[0])))


def small(a: np.ndarray, resample: int) -> np.ndarray:
    im = Image.fromarray(a)
    im.thumbnail((SIDE, SIDE), resample)
    return np.array(im)


def drawn(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    photo = small(rgb, Image.Resampling.LANCZOS).astype(float)
    m = small(mask.astype(np.uint8) * 255, Image.Resampling.NEAREST) > 0
    photo[m] = photo[m] * 0.55 + np.array([255, 40, 160]) * 0.45
    photo[m & ~binary_erosion(m, iterations=2)] = (255, 255, 0)
    return Image.fromarray(photo.astype(np.uint8))


def draw(scores: Path, out: Path, shard: tuple[int, int]) -> None:
    torch.set_num_threads(sc.THREADS)
    models, photos = wrong(scores)
    many = sc.ManyDecoders({m: sc.decoder_file(m) for m in models})
    if many.sha256 != json.loads((scores / "models.json").read_text()):
        raise SystemExit("the decoders here are not the ones scored")
    out.mkdir(parents=True, exist_ok=True)
    for n, (path, p) in enumerate(photos.items()):
        if n % shard[1] != shard[0]:
            continue
        rgb = sc.load(path)
        Image.fromarray(small(rgb, Image.Resampling.LANCZOS)).save(out / f"{photo_id(path)}.jpg", quality=88)
        for m, (mask, _) in many.masks(rgb).items():
            if mask_sha256(mask) != p["models"][m]["mask_sha256"]:
                raise SystemExit(f"{path}, {m}: not the mask that was scored")
            drawn(rgb, mask > 0).save(out / f"{photo_id(path)}__{m}.jpg", quality=88)
        print(f"shard {shard[0]}: {n + 1}/{len(photos)}", flush=True)


def page(scores: Path, out: Path) -> None:
    models, photos = wrong(scores)
    e, body = html.escape, []
    for negative, title in ((False, "Bean photos lost"), (True, "Negatives masked")):
        some = {p: v for p, v in photos.items() if v["negative"] == negative}
        count = " · ".join(f"{m} <b>{sum(bool(v['models'][m]['what']) for v in some.values())}</b>" for m in models)
        body.append(f"<h2>{title}: {len(some)} photos</h2><p>{count}</p>")
        for path, v in some.items():
            name = photo_id(path)
            bad = sum(bool(x["what"]) for x in v["models"].values())
            cells = [f'<figure><img loading="lazy" src="{e(name)}.jpg"><figcaption>the photo</figcaption></figure>']
            for m, x in v["models"].items():
                iou = "" if x["iou"] is None or negative else f", IoU {x['iou']:.2f}"
                cells.append(f'<figure class="{"bad" if x["what"] else ""}"><img loading="lazy" src="{e(name)}__{m}.jpg">'
                             f'<figcaption><b>{m}</b><br>{x["what"] or "right"}, {x["area"]:.1%}{iou}</figcaption></figure>')
            body.append(f"<h3>{e(path.removeprefix('dataset/'))}</h3><p>{', '.join(v['sets'])} · wrong for {bad} of {len(models)}</p>"
                        f'<div class="row">{"".join(cells)}</div>')
    missing = [f for p in photos for f in [f"{photo_id(p)}.jpg", *(f"{photo_id(p)}__{m}.jpg" for m in models)] if not (out / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pictures not drawn, e.g. {missing[0]}")
    (out / "index.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>ML-47: every lost and masked photo</title>
<style>body{{font:14px system-ui;margin:20px;background:#fafafa}}h3{{margin:28px 0 2px;font-size:14px}}p{{margin:2px 0 8px;color:#555}}
.row{{display:flex;flex-wrap:wrap;gap:8px}}figure{{margin:0;width:200px;border:3px solid #ccc;background:#fff}}figure.bad{{border-color:#d22}}
img{{width:100%;display:block}}figcaption{{padding:4px;font-size:12px}}</style>
<h1>ML-47: every photo a model lost or masked</h1>
<p>Pink with a yellow edge: the mask. Red frame: wrong. A bean photo is lost with a mask under 1.745% of the photo, or one with an IoU
under 0.5 with the label; a negative is masked from 1.745%. The percentage is the mask's share of the photo.</p>
{"".join(body)}""")
    print(f"{out / 'index.html'}: {len(photos)} photos")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("draw", "page"))
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    out = (REPO_ROOT / args.out).resolve()
    if args.what == "draw":
        i, n = map(int, args.shard.split("/"))
        draw(args.scores.resolve(), out, (i, n))
    else:
        page(args.scores.resolve(), out)


if __name__ == "__main__":
    main()
