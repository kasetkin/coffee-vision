"""Ticket ML-51 P3 (D11, D12): the average of the seeds' heads against its members, and against the live head, on
photos they did not train on.

    python analysis/ml51/oob_average.py embed --seeds 42 123 7 1 2 3 --live 302 --out outputs/ml51/embeddings
    python analysis/ml51/oob_average.py score --exps 310 311 312 313 314 315 --single 311 --live 302 \\
        --embeddings outputs/ml51/embeddings --out analysis/ml51/oob_average.csv

Each seed splits the pool its own way, so nearly every photo trained some member and the average has no test split.
Each photo is therefore scored by the average of only the heads that did not train on it, against those same heads
singly. With six seeds that is about two heads a photo, so it stands in for the shipped average of six; it is not
that head's score. The photos of one shoot are in training and out of it (the split is by photo), so no number here
says how a head does on a new shoot.

`embed` writes one <folder id>__<photo>.npy per photo: the features of the 40 patches serving draws (the pool's crop
and mask, infer.sample_patches at the seed key [42, 0], the frozen backbone). A head is one linear layer on them, so
`score` reads any number of heads in seconds and embeds nothing. Which photos a run trained on is rebuilt from
dvc.lock, dataset/classes.txt and the seed at the commit it trained on, and `score` refuses a run whose archived
predictions name other held-out photos. Rerunning `embed` does the photos still missing.

An answer is what a visitor would be told, but for the OOD guard: none if the top class is withheld (Nicaragua, D3).
Nicaragua's own photos are left out. Tests: tests/test_ml51_oob_average.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "analysis" / "ml43", REPO / "analysis" / "ml51"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import head_on_photos  # noqa: E402
import scratch_pool  # noqa: E402
from coffeecv import infer, model_io  # noqa: E402
from coffeecv.archive_experiment import EXPERIMENTS_DIR  # noqa: E402
from coffeecv.class_list import ClassList, load_classes  # noqa: E402
from coffeecv.config import RunConfig  # noqa: E402
from coffeecv.dataset import CAPTURES, CapturePhoto, split_photos_by_class  # noqa: E402

POOL = REPO / CAPTURES[0]
WITHHELD = {"Nicaragua"}        # D3
N_PATCHES, SEED_KEY, BATCH = 40, [42, 0], 32
READOUT = "cls_mean"
BOOT = 10_000


def pool_at(rev: str) -> tuple[str, dict[str, str]]:
    """(the pool's md5, {photo key: crop path in the pool}) as dvc.lock had it at `rev`. A photo's key is
    <folder id>/<crop name>: a class folder's name may change between revisions, its id does not."""
    md5 = scratch_pool.out_md5(scratch_pool.lock_at(rev), CAPTURES[0])
    crops = [r for r in scratch_pool.listing(scratch_pool.CACHE, md5) if r.endswith(scratch_pool.CROP_SUFFIX)]
    return md5, {f"{scratch_pool.CLASS_DIR_RE.match(Path(r).parent.name).group(1)}/{Path(r).name}": r for r in crops}


def classes_at(rev: str) -> ClassList:
    text = subprocess.run(["git", "show", f"{rev}:dataset/classes.txt"], cwd=REPO, check=True, capture_output=True).stdout
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "classes.txt").write_bytes(text)
        return load_classes(Path(d) / "classes.txt")


def split_at(rev: str, seed: int, frac: dict[str, float]) -> dict[str, set[str]]:
    """{split: photo keys} that a fit at `seed` on `rev`'s pool draws: dataset's own split, on the pool's listing."""
    _, crops = pool_at(rev)
    classes, out = classes_at(rev), {"train": set(), "val": set(), "test": set()}
    for i, country in enumerate(classes.keys):
        photos = [CapturePhoto(Path(CAPTURES[0]).name, k.split("/")[1], Path(r), k.split("/")[0])
                  for k, r in crops.items() if k.split("/")[0] in classes.folders[country]]
        for split, chosen in split_photos_by_class(photos, seed, i, frac).items():
            out[split] |= {f"{p.folder_id}/{p.name}" for p in chosen}
    return out


def fractions(config) -> dict[str, float]:
    return {s: config[f"{s}_photo_frac"] for s in ("train", "val", "test")}


@dataclass
class Run:
    """A recorded fit on the tracked pool."""
    exp: int
    dir: Path
    config: dict

    @classmethod
    def read(cls, exp: int) -> Run:
        [d] = EXPERIMENTS_DIR.glob(f"exp{exp}__*")
        config = json.loads((d / "config.json").read_text())
        if list(config["train_capture_dirs"]) != list(CAPTURES):
            raise SystemExit(f"exp{exp} was fitted on {config['train_capture_dirs']}, not the tracked pool")
        return cls(exp, d, config)

    def split(self) -> dict[str, set[str]]:
        return split_at(self.config["env"]["git_commit"], self.config["seed"], fractions(self.config))

    def predicted(self) -> set[str]:
        """The photos its archived validation and test predictions name."""
        return {f"{r['folder_id']}/{r['photo']}" for s in ("val", "test")
                for r in csv.DictReader((self.dir / f"predictions_{s}.csv").read_text().splitlines())}

    def trained(self) -> set[str]:
        split = self.split()
        if split["val"] | split["test"] != self.predicted():
            raise SystemExit(f"exp{self.exp}: the split rebuilt here is not the one its predictions name")
        return split["train"]

    def head(self) -> dict[str, np.ndarray]:
        """Its head, from its run directory, which must still be this run's: a later fit there overwrites it."""
        import torch
        run_dir = REPO / self.config["dino"]["run_dir"]
        if (run_dir / "predictions_test.csv").read_bytes() != (self.dir / "predictions_test.csv").read_bytes():
            raise SystemExit(f"{run_dir} no longer holds exp{self.exp}'s run")
        ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        if (ck["class_ids"], ck["readout"]) != (self.config["class_ids"], READOUT):
            raise SystemExit(f"{run_dir}/model.pt: not a {READOUT} head over exp{self.exp}'s classes")
        return {k: v.double().numpy() for k, v in ck["head"].items()}


def needed(photos: set[str], trained: dict[int, set[str]], live: set[str] | None) -> set[str]:
    """The photos some comparison reads: two or more heads did not train on them, or one did not and nor did the
    live head (`live`: what it trained on; None without one)."""
    out = {p: sum(p not in t for t in trained.values()) for p in photos}
    return {p for p, n in out.items() if n >= 2 or (n and live is not None and p not in live)}


def photo_probs(head: dict, x: np.ndarray) -> np.ndarray:
    """A photo's class probabilities from its patches' features: softmax per patch, then the mean, as serving pools."""
    z = x @ head["weight"].T + head["bias"]
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).mean(axis=0)


def answer(head: dict, x: np.ndarray, classes: list[str], withheld: set[str]) -> str:
    top = classes[int(photo_probs(head, x).argmax())]
    return "" if top in withheld else top


def average(heads: list[dict]) -> dict:
    """dino_classifier.average_heads, on arrays."""
    return {k: np.mean([h[k] for h in heads], axis=0) for k in heads[0]}


def compare(photos: dict[str, str], features, heads: dict[int, dict], trained: dict[int, set[str]],
            classes: list[str], withheld: set[str]) -> list[dict]:
    """Per photo ({key: country}) that two or more heads did not train on: each one's answer, and their average's."""
    rows = []
    for photo, true in photos.items():
        out = [e for e in heads if photo not in trained[e]]
        if len(out) < 2 or true in withheld:
            continue
        x = features[photo]
        rows.append({"photo": photo, "true": true, "average": answer(average([heads[e] for e in out]), x, classes, withheld),
                     "members": {e: answer(heads[e], x, classes, withheld) for e in out}})
    return rows


def member_share(row: dict, country: str) -> float:
    return sum(a == country for a in row["members"].values()) / len(row["members"])


def right(rows: list[dict]) -> tuple[float, float]:
    """Photos right: the average's, and its members' mean, each photo counted once."""
    return (float(sum(r["average"] == r["true"] for r in rows)), float(sum(member_share(r, r["true"]) for r in rows)))


def macro_f1(rows: list[dict]) -> tuple[float, float]:
    """Photo macro-F1 over the countries present: the average's, and its members', a photo's weight shared among them."""
    out = []
    for share in (lambda r, c: float(r["average"] == c), member_share):
        f1 = []
        for c in sorted({r["true"] for r in rows}):
            tp = sum(share(r, c) for r in rows if r["true"] == c)
            fp = sum(share(r, c) for r in rows if r["true"] != c)
            f1.append(2 * tp / (tp + fp + sum(r["true"] == c for r in rows)))
        out.append(float(np.mean(f1)))
    return out[0], out[1]


def interval(gain: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the summed per-photo gain, photos resampled."""
    rng = np.random.default_rng(0)
    totals = [gain[rng.integers(0, len(gain), len(gain))].sum() for _ in range(BOOT)]
    return float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5))


def report_members(rows: list[dict]) -> str:
    avg, mem = right(rows)
    gain = np.array([(r["average"] == r["true"]) - member_share(r, r["true"]) for r in rows])
    f_avg, f_mem = macro_f1(rows)
    lo, hi = interval(gain)
    out = [f"1. The average against its members: {len(rows)} photos two or more heads did not train on "
           f"({np.mean([len(r['members']) for r in rows]):.2f} heads a photo)",
           f"   photos right: average {avg:.0f}, members {mem:.1f}; difference {avg - mem:+.1f}, 95% photo bootstrap "
           f"[{lo:+.1f}, {hi:+.1f}]",
           f"   photo macro-F1: average {f_avg:.4f}, members {f_mem:.4f}; difference {f_avg - f_mem:+.4f}",
           f"   {'country':12s} {'photos':>6s} {'average':>8s} {'members':>8s}"]
    for c in sorted({r["true"] for r in rows}):
        rs = [r for r in rows if r["true"] == c]
        a, m = right(rs)
        out.append(f"   {c:12s} {len(rs):6d} {a:8.0f} {m:8.1f}")
    return "\n".join(out)


def against_live(photos: dict[str, str], features, candidate, live: dict, live_trained: set[str], classes: list[str],
                 withheld: set[str]) -> list[dict]:
    """Per photo the live head did not train on: its answer and the candidate's. `candidate(photo)` is the head to
    read the photo with, or None where the candidate trained on it."""
    rows = []
    for photo, true in photos.items():
        head = None if photo in live_trained or true in withheld else candidate(photo)
        if head is not None:
            rows.append({"photo": photo, "true": true, "live": answer(live, features[photo], classes, withheld),
                         "new": answer(head, features[photo], classes, withheld)})
    return rows


def report_live(title: str, rows: list[dict]) -> str:
    out = [f"{title}: {len(rows)} photos neither trained on",
           f"   {'country':12s} {'photos':>6s} {'live':>5s} {'new':>5s} {'gained':>6s} {'lost':>5s}"]
    for c in [*sorted({r["true"] for r in rows}), "all"]:
        rs = [r for r in rows if c in ("all", r["true"])]
        was, now = [r["live"] == r["true"] for r in rs], [r["new"] == r["true"] for r in rs]
        out.append(f"   {c:12s} {len(rs):6d} {sum(was):5d} {sum(now):5d} "
                   f"{sum(n and not w for w, n in zip(was, now)):6d} {sum(w and not n for w, n in zip(was, now)):5d}")
    return "\n".join(out)


def feature_file(out: Path, photo: str) -> Path:
    return out / f"{photo.replace('/', '__')}.npy"


class Features:
    """`embed`'s folder, read a photo at a time."""

    def __init__(self, folder: Path):
        self.folder = folder

    def __getitem__(self, photo: str) -> np.ndarray:
        return np.load(feature_file(self.folder, photo)).astype(np.float64)


_CFG: RunConfig | None = None


def patches(job: tuple[str, str]) -> tuple[str, np.ndarray]:
    """(photo key, the model inputs of its patches), as infer.classify_segmented makes them."""
    global _CFG
    if _CFG is None:
        _CFG = RunConfig.from_params_yaml()
    photo, crop = job
    drawn, _ = infer.sample_patches(head_on_photos.pool_photo(POOL / crop), _CFG, N_PATCHES, SEED_KEY)
    return photo, np.stack([model_io.eval_patch(p, _CFG.patch_resize) for p in drawn])


def embed(todo: dict[str, str], out: Path, meta: dict, threads: int, workers: int) -> None:
    import torch

    from coffeecv.backbones import build_backbone
    torch.set_num_threads(threads)
    bb = build_backbone("dinov3_vitb16")
    meta = {**meta, "weights_sha256": bb.weights_sha256, "readout": READOUT, "n_patches": N_PATCHES, "seed_key": SEED_KEY}
    out.mkdir(parents=True, exist_ok=True)
    known = out / "meta.json"
    if known.exists() and json.loads(known.read_text()) != meta:
        raise SystemExit(f"{out} holds features of something else: {known.read_text()}")
    known.write_text(json.dumps(meta, indent=1) + "\n")
    left = [(k, r) for k, r in sorted(todo.items()) if not feature_file(out, k).exists()]
    print(f"{len(todo)} photos, {len(todo) - len(left)} done before", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(left), 16):                       # a few photos' inputs in memory at a time
            for photo, x in pool.map(patches, left[start:start + 16]):
                with torch.no_grad():
                    f = torch.cat([bb.features(torch.from_numpy(x[i:i + BATCH]))[READOUT] for i in range(0, len(x), BATCH)])
                tmp = out / "part.tmp"
                with open(tmp, "wb") as fh:
                    np.save(fh, f.numpy())
                os.replace(tmp, feature_file(out, photo))
            done = min(start + 16, len(left))
            print(f"{done}/{len(left)}  {(time.time() - t0) / done:.2f} s a photo", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed", help="the features of the photos a comparison of these seeds needs")
    e.add_argument("--seeds", type=int, nargs="+", required=True, help="the fits' seeds, on --rev's pool")
    e.add_argument("--rev", default="HEAD")
    e.add_argument("--also", type=int, nargs="*", default=[], help="recorded runs whose own comparison is wanted too")
    e.add_argument("--live", type=int)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--limit", type=int, help="only the first N photos: a trial")
    e.add_argument("--threads", type=int, default=6)
    e.add_argument("--workers", type=int, default=2, help="processes that read crops and cut patches")
    s = sub.add_parser("score", help="the comparisons")
    s.add_argument("--exps", type=int, nargs="+", required=True)
    s.add_argument("--single", type=int, help="the run that ships if the average is no better (exp311)")
    s.add_argument("--live", type=int)
    s.add_argument("--embeddings", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    live = Run.read(a.live) if a.live else None
    live_trained = live.trained() if live else None

    if a.command == "embed":
        md5, crops = pool_at(a.rev)
        cfg = RunConfig.from_params_yaml()
        frac = {"train": cfg.train_photo_frac, "val": cfg.val_photo_frac, "test": cfg.test_photo_frac}
        want = needed(set(crops), {sd: split_at(a.rev, sd, frac)["train"] for sd in a.seeds}, live_trained)
        if a.also:
            want |= needed(set(crops), {x: Run.read(x).trained() for x in a.also}, live_trained)
        todo = {k: crops[k] for k in sorted(want)[:a.limit]}
        missing = [r for r in todo.values() if not (POOL / r).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} crops of {a.rev}'s pool are not in {POOL}: {missing[:3]}")
        embed(todo, a.out, {"pool_md5": md5}, a.threads, a.workers)
        return 0

    runs = {x: Run.read(x) for x in a.exps}
    if a.single is not None and a.single not in runs:
        ap.error("--single is one of --exps")
    classes = runs[a.exps[0]].config["class_ids"]
    if any(r.config["class_ids"] != classes for r in [*runs.values(), *([live] if live else [])]):
        raise SystemExit("the runs do not share a class list")
    md5 = json.loads((a.embeddings / "meta.json").read_text())["pool_md5"]
    heads, trained = {x: r.head() for x, r in runs.items()}, {x: r.trained() for x, r in runs.items()}
    country = {f: c for c, fs in classes_at("HEAD").folders.items() for f in fs}
    here = {p.name[:-4].replace("__", "/", 1) for p in a.embeddings.glob("*.npy")}
    lacking = needed(set(pool_at("HEAD")[1]), trained, live_trained) - here
    if lacking:
        raise SystemExit(f"{len(lacking)} photos these runs need are not embedded; rerun embed: {sorted(lacking)[:3]}")
    photos, feats = {k: country[k.split("/")[0]] for k in sorted(here)}, Features(a.embeddings)

    rows = compare(photos, feats, heads, trained, classes, WITHHELD)
    text = [f"exp{', exp'.join(map(str, a.exps))} on the pool {md5}; Nicaragua's photos left out, and Nicaragua no answer",
            report_members(rows)]
    if live:
        def oob_average(photo):
            out = [heads[x] for x in a.exps if photo not in trained[x]]
            return average(out) if out else None
        text.append(report_live(f"2. The average (its heads that did not train on the photo) against exp{a.live}",
                                against_live(photos, feats, oob_average, live.head(), live_trained, classes, WITHHELD)))
        if a.single is not None:
            text.append(report_live(f"3. exp{a.single} alone against exp{a.live}", against_live(
                photos, feats, lambda p: None if p in trained[a.single] else heads[a.single], live.head(), live_trained,
                classes, WITHHELD)))
    print("\n\n".join(text))
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["photo", "true", "average", *(f"exp{x}" for x in a.exps)])
        for r in rows:
            wr.writerow([r["photo"], r["true"], r["average"] or "none",
                         *("trained" if x not in r["members"] else r["members"][x] or "none" for x in a.exps)])
    a.out.with_suffix(".txt").write_text("\n\n".join(text) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
