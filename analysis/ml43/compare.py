"""Ticket ML-43 P1 (for P6): the xl0_v8 side against the baseline side, paired by seed, with no bar and no verdict
(ADR 0002: the owner decides).

    python analysis/ml43/compare.py --base 298 299 300 --new 301 302 303 --label xl0v8 \\
        --prior 295 296 297                                                                       # P6
    python analysis/ml43/compare.py --base 295 296 297 --new 295 296 297 --label self \\
        --cache /workspace/.dvc/cache/files/md5                                                   # P1's check

Reads archived runs in experiments/ only; trains nothing. Writes analysis/ml43/compare_<label>.txt:

  1. ADR 0002's printout (coffeecv.compare_experiments' paired table: both sides' val and test macro-F1 per seed, the
     deltas, their mean and range, per-class F1).
  2. Each run's F1 recomputed from its predictions against metrics.json, and each class's photos per split per seed.
     The training photos are not in the record: the split is recomputed (dataset.split_photos_by_class) from the
     pool the run read, data/segcropped/pool's listing in dvc.lock at the run's commit (read from the DVC cache,
     --cache) or a scratch pool's files on disk, and its val and test photos checked against the predictions. With no
     pool to read, only val and test are counted.
  3. The mean paired change in test macro-F1 with analysis/ml37/p7_compare.py's photo bootstrap (photos resampled
     within each class, one draw for a photo both sides have), and val's beside it.
  4. Each class's mean paired test F1 change, its bootstrap interval beside it.
  5. Nicaragua's photos per split at each seed (ticket R1, D3), finding 2's JPEG/DNG twins marked: its photos are
     near-copies, so a twin in training and the other in test makes its F1 optimistic.
  6. The photo answers that changed (argmax of the photo's mean patch probability, as serving averages), each listed,
     and the share of patch predictions that changed.
  7. Each side's val and test macro-F1 without Nicaragua: its patches dropped, the other classes' F1 averaged, and a
     patch of another class answered Nicaragua still an error (it is counted beside). The paired change follows, and
     --prior runs (the 10-class runs before Nicaragua, exp295-297 for P6) are listed as recorded: their pool was
     older, so their photos differ and they are not paired.

The runs' metrics.json class_ids must be the same list (docs/agents/experiments.md), and the seeds pair one to one.

Tests: tests/test_ml43_compare.py.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coffeecv import compare_experiments  # noqa: E402
from coffeecv.class_list import load_classes  # noqa: E402
from coffeecv.dataset import CapturePhoto, split_photos_by_class  # noqa: E402
from coffeecv.merge_rig import CLASS_DIR_RE, CROP_SUFFIX  # noqa: E402

_spec = importlib.util.spec_from_file_location("ml43_p7_compare", ROOT / "analysis" / "ml37" / "p7_compare.py")
p7 = importlib.util.module_from_spec(_spec)
sys.modules["ml43_p7_compare"] = p7      # its dataclasses look their module up
_spec.loader.exec_module(p7)

OUT_DIR = Path(__file__).resolve().parent
CACHE = ROOT / ".dvc" / "cache" / "files" / "md5"
TRACKED_POOL = "data/segcropped/pool"
SPLITS = ("train", "val", "test")
N_BOOT = p7.N_BOOT
RNG_SEED = 20261210
NICARAGUA = "Nicaragua"
# Plan finding 2: the JPEG and DNG twins of one Nicaragua shot (similarity 0.90), among 6 of its 7 pool photos taken
# on 2026-11-23 within about two minutes.
TWINS = (("20261123_103229_Pixel_9_Pro_Nicaragua__cropped.jxl", "20261123_103231_Pixel_9_Pro_Nicaragua__cropped.jxl"),)


def short(photo: str) -> str:
    """A photo's date and time, its name's first two fields."""
    return "_".join(photo.split("_")[:2])


def twin_of(photo: str) -> str | None:
    for a, b in TWINS:
        if photo in (a, b):
            return b if photo == a else a
    return None


def config(e: int) -> dict:
    return json.loads((p7.exp_dir(e) / "config.json").read_text())


def class_ids(e: int) -> list[str]:
    return json.loads((p7.exp_dir(e) / "metrics.json").read_text())["class_ids"]


def pool_photos(cfg: dict, cache: Path) -> tuple[dict[str, list[str]] | None, str]:
    """({class folder id: [crop names]} of the pool the run read, where it came from), or (None, why not)."""
    [pool] = cfg["train_capture_dirs"]
    rels: list[str] = []
    if pool == TRACKED_POOL:
        commit = cfg.get("env", {}).get("git_commit")
        try:
            lock = yaml.safe_load(subprocess.run(["git", "show", f"{commit}:dvc.lock"], cwd=ROOT, check=True,
                                                 capture_output=True, text=True).stdout)
        except subprocess.CalledProcessError:
            return None, f"dvc.lock at the run's commit {commit} is not readable"
        md5 = next((o["md5"] for st in lock["stages"].values() for o in st.get("outs") or []
                    if o["path"] == TRACKED_POOL), None)
        obj = cache / md5[:2] / md5[2:] if md5 else None
        if obj is None or not obj.is_file():
            return None, f"{TRACKED_POOL}'s listing {md5} at {commit} is not in the DVC cache at {cache}"
        rels = [e["relpath"] for e in json.loads(obj.read_bytes())]
        where = f"{TRACKED_POOL} at {commit[:7]} ({md5})"
    else:
        d = ROOT / pool
        if not d.is_dir():
            return None, f"the scratch pool {pool} is not on disk"
        rels = [p.relative_to(d).as_posix() for p in d.glob(f"class_*/*{CROP_SUFFIX}")]
        where = f"the scratch pool {pool}, on disk"
    out: dict[str, list[str]] = {}
    for rel in rels:
        folder, name = Path(rel).parent.name, Path(rel).name
        if name.endswith(CROP_SUFFIX) and (m := CLASS_DIR_RE.match(folder)):
            out.setdefault(m.group(1), []).append(name)
    return out, where


def photo_splits(e: int, cache: Path) -> tuple[dict[str, dict[str, list[str]]], str]:
    """{class: {split: [photo names]}} of run e, and where its training photos came from. Val and test are the
    predictions'; train is the recomputed split's, which must give the predictions' val and test, or None."""
    cfg = config(e)
    ids = class_ids(e)
    recorded = {c: {s: set() for s in ("val", "test")} for c in ids}
    for split in ("val", "test"):
        with open(p7.exp_dir(e) / f"predictions_{split}.csv", newline="") as f:
            for r in csv.DictReader(f):
                recorded[r["true_label"]][split].add(r["photo"])
    pool, where = pool_photos(cfg, cache)
    out: dict[str, dict] = {}
    folders = load_classes(ROOT / cfg["classes_file"]).folders
    frac = {s: cfg[f"{s}_photo_frac"] for s in SPLITS}
    for idx, c in enumerate(ids):
        if pool is None:
            out[c] = {"train": None, **{s: sorted(recorded[c][s]) for s in ("val", "test")}}
            continue
        capture = Path(cfg["train_capture_dirs"][0]).name
        photos = [CapturePhoto(capture, n, Path(n), f) for f in folders[c] for n in pool.get(f, [])]
        split = {s: [p.name for p in ps] for s, ps in split_photos_by_class(photos, cfg["seed"], idx, frac).items()}
        for s in ("val", "test"):
            if set(split[s]) != recorded[c][s]:
                raise SystemExit(f"exp{e} {c}: the split recomputed from {where} is not the run's {s} photos")
        out[c] = split
    return out, where


def changed_answers(base, new) -> list[tuple[str, str, str, str]]:
    """On photos both sides have: (photo, true class, base answer, new answer) where the answer changed. A photo's
    answer is the argmax of its patches' mean probability, as p7_compare.photo_answers takes it."""
    def answers(pr) -> dict:
        rows: dict = {}
        for i, key in enumerate(pr.photos):
            rows.setdefault(key, []).append(i)
        return {key: int(pr.prob[ix].mean(axis=0).argmax()) for key, ix in rows.items()}
    a, b = answers(base), answers(new)
    return [(key[2], key[0], base.classes[a[key]], new.classes[b[key]])
            for key in sorted(a.keys() & b.keys()) if a[key] != b[key]]


def without_nicaragua(e: int, split: str) -> tuple[float, int]:
    """(run e's macro-F1 over its classes but Nicaragua, with Nicaragua's patches dropped; how many patches of other
    classes it answered Nicaragua, each counted as an error)."""
    with open(p7.exp_dir(e) / f"predictions_{split}.csv", newline="") as f:
        rows = [(r["true_label"], r["pred_label"]) for r in csv.DictReader(f) if r["true_label"] != NICARAGUA]
    others = [c for c in class_ids(e) if c != NICARAGUA]
    y, pred = zip(*rows)
    return (float(f1_score(y, pred, labels=others, average="macro", zero_division=0)),
            sum(p == NICARAGUA for p in pred))


def run(base: list[int], new: list[int], label: str, n_boot: int = N_BOOT, rng_seed: int = RNG_SEED,
        cache: Path = CACHE, prior: list[int] | None = None) -> str:
    lines: list[str] = []
    out = lines.append

    if len(base) != len(new):
        raise SystemExit("pair the runs one to one: as many --new as --base")
    ids = {e: class_ids(e) for e in [*base, *new]}
    if len({tuple(v) for v in ids.values()}) != 1:
        raise SystemExit("the runs' metrics.json class_ids differ (docs/agents/experiments.md): "
                         + "; ".join(f"exp{e} {v}" for e, v in ids.items()))
    seeds = [config(b)["seed"] for b in base]
    if seeds != [config(n)["seed"] for n in new]:
        raise SystemExit(f"seeds differ: base {seeds}, new {[config(n)['seed'] for n in new]}")
    classes = ids[base[0]]
    others = sorted(c for c in classes if c != NICARAGUA)
    for e in prior or []:
        if sorted(class_ids(e)) != others:
            raise SystemExit(f"--prior exp{e}'s class_ids {class_ids(e)} are not these runs' classes without "
                             f"{NICARAGUA}")

    out(f"ML-43 ({label}): exp {' '.join(map(str, new))} against exp {' '.join(map(str, base))}, paired by seed "
        f"({', '.join(map(str, seeds))}); {len(classes)} classes. No bar and no verdict: the owner decides (ADR 0002).")
    out("Generated by analysis/ml43/compare.py from experiments/ (read only). Metrics are patch macro-F1, as recorded.")
    out("")
    out("1. ADR 0002's printout (coffeecv.compare_experiments, paired):")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        compare_experiments.paired([str(n) for n in new], [str(b) for b in base])
    lines.extend("  " + s if s else "" for s in buf.getvalue().rstrip("\n").split("\n"))
    out("")

    preds = {split: [(p7.load_preds(b, split), p7.load_preds(n, split)) for b, n in zip(base, new)]
             for split in ("test", "val")}
    out("2. The recomputed statistic against the record, and each class's photos per split")
    for split in ("test", "val"):
        for (pb, pn), b, n in zip(preds[split], base, new):
            p7.check_against_metrics(b, split, pb, out)
            if n != b:
                p7.check_against_metrics(n, split, pn, out)
    splits = {}
    for s, b, n in zip(seeds, base, new):
        splits[s] = {"base": photo_splits(b, cache), "new": photo_splits(n, cache) if n != b else None}
        splits[s]["new"] = splits[s]["new"] or splits[s]["base"]
        sides = [("both sides", splits[s]["base"])] if splits[s]["new"][0] == splits[s]["base"][0] else \
            [(f"base exp{b}", splits[s]["base"]), (f"new exp{n}", splits[s]["new"])]
        for name, (sp, where) in sides:
            counted = any(sp[c]["train"] is not None for c in classes)
            out(f"  seed {s:>3}, {name} " + (f"(training photos from {where}):" if counted else
                                              f"(training photos not counted: {where}):"))
            out(f"    {'class':12s} {'pooled':>6} {'train':>5} {'val':>4} {'test':>4}")
            for c in classes:
                tr = sp[c]["train"]
                pooled = "?" if tr is None else str(len(tr) + len(sp[c]["val"]) + len(sp[c]["test"]))
                out(f"    {c:12s} {pooled:>6} {'?' if tr is None else len(tr):>5} {len(sp[c]['val']):>4} "
                    f"{len(sp[c]['test']):>4}")
    out("")

    pairs = {split: [p7.make_pair(s, pb, pn) for s, (pb, pn) in zip(seeds, preds[split])] for split in ("test", "val")}
    for pr in pairs["test"]:
        bo = sum(len(x) for _, x, _ in pr.strata)
        no = sum(len(x) for _, _, x in pr.strata)
        if bo or no:
            out(f"  NOTE seed {pr.seed}: test photos not shared, base's only {bo}, new's only {no}; they are drawn "
                "apart, so the interval below is wider than a fully paired one.")
    t = p7.summarize(pairs["test"], n_boot, rng_seed)
    v = p7.summarize(pairs["val"], n_boot, rng_seed + 1)
    out(f"3. Mean paired change in test macro-F1, photo bootstrap ({n_boot} resamples, RNG seed {rng_seed})")
    for pr, d in zip(pairs["test"], t.per_seed):
        out(f"  seed {pr.seed:>3}: {d:+.4f}")
    out(f"  mean {t.mean:+.4f}; bootstrap SE {t.se:.4f}; 95% interval [{t.lo:+.4f}, {t.hi:+.4f}]")
    out(f"  val, the same statistic: mean {v.mean:+.4f} (per seed " + ", ".join(f"{d:+.4f}" for d in v.per_seed)
        + f"), 95% interval [{v.lo:+.4f}, {v.hi:+.4f}]")
    out("")

    out("4. Each class's mean paired test F1 change over the seeds, worst first (bootstrap 95% interval beside it)")
    for c in np.argsort(t.class_mean, kind="stable"):
        n_test = sorted({len(splits[s]["base"][0][classes[c]]["test"]) for s in seeds})
        out(f"  {classes[c]:12s} {t.class_mean[c]:+.4f}  [{t.class_lo[c]:+.4f}, {t.class_hi[c]:+.4f}]  "
            f"test photos per seed {'/'.join(map(str, n_test))}")
    out("")

    out(f"5. {NICARAGUA}'s photos per split (ticket R1; plan finding 2: 6 of its 7 pool photos are one two-minute "
        "shoot, and [twin of X] marks a JPEG/DNG pair)")
    if NICARAGUA not in classes:
        out(f"  {NICARAGUA} is not in these runs' classes.")
    for s in seeds:
        sides = [("", splits[s]["base"])] if splits[s]["new"][0] == splits[s]["base"][0] else \
            [(" base", splits[s]["base"]), (" new", splits[s]["new"])]
        for name, (sp, _) in sides:
            if NICARAGUA not in sp:
                continue
            out(f"  seed {s:>3}:{name}")
            where = {}
            for split in SPLITS:
                photos = sp[NICARAGUA][split]
                if photos is None:
                    out(f"    {split}: (not recorded: no pool to recompute it from)")
                    continue
                where.update({p: split for p in photos})
                out(f"    {split}: " + (", ".join(
                    p.removesuffix(CROP_SUFFIX) + (f" [twin of {short(t)}]" if (t := twin_of(p)) else "")
                    for p in photos) or "(none)"))
            for a, b in TWINS:
                if a in where and b in where and where[a] != where[b]:
                    out(f"    the twins {short(a)} and {short(b)} are split, {where[a]} and {where[b]}")
    out("")

    out("6. Photo answers that changed on photos both sides have, and patch predictions that changed")
    for split in ("test", "val"):
        for (pb, pn), s in zip(preds[split], seeds):
            changed = changed_answers(pb, pn)
            if not changed:
                out(f"  seed {s:>3} {split}: no photo answer changed")
            for photo, true, a, b in changed:
                verdict = ("right -> wrong" if a == true else "wrong -> right" if b == true else "wrong -> wrong")
                out(f"  seed {s:>3} {split}: {photo} ({true}): {a} -> {b}, {verdict}")
    for (pb, pn), s in zip(preds["test"], seeds):
        n_cmp, ch = p7.patch_changes(pb, pn)
        share = f"{ch}/{n_cmp} ({ch / n_cmp:.1%})" if n_cmp else "none comparable"
        out(f"  seed {s:>3} test: patch predictions changed {share} (classes with the same photos in the same order)")
    out("")

    out(f"7. Without {NICARAGUA}: macro-F1 over the other {len(others)} classes, {NICARAGUA}'s patches dropped; a "
        f"patch answered {NICARAGUA} stays an error")
    if NICARAGUA not in classes:
        out(f"  {NICARAGUA} is not in these runs' classes.")
    else:
        out(f"  {'':8s}  {'base':^25s} | {'new':^25s}")
        rows = [(s, {sp: without_nicaragua(b, sp) for sp in ("val", "test")},
                 {sp: without_nicaragua(n, sp) for sp in ("val", "test")}) for s, b, n in zip(seeds, base, new)]
        for s, bw, nw in rows:
            out(f"  seed {s:>3}  val {bw['val'][0]:.4f}  test {bw['test'][0]:.4f} | "
                f"val {nw['val'][0]:.4f}  test {nw['test'][0]:.4f}")
        for side, k in (("base", 1), ("new", 2)):
            for r in rows:
                out(f"  {side} seed {r[0]:>3}: {r[k]['val'][1]} val and {r[k]['test'][1]} test patches of other "
                    f"classes answered {NICARAGUA}")
        for sp in ("val", "test"):
            d = [nw[sp][0] - bw[sp][0] for _, bw, nw in rows]
            out(f"  {sp} Δ mean {np.mean(d):+.4f} (per seed " + ", ".join(f"{x:+.4f}" for x in d) + ")")
        if prior:
            out("  Prior runs, as recorded (an older pool: different photos, so not paired with either side):")
            for e in prior:
                m = json.loads((p7.exp_dir(e) / "metrics.json").read_text())["splits"]
                out(f"    exp{e} (seed {config(e)['seed']}): val {m['val']['macro_f1']:.4f}, "
                    f"test {m['test']['macro_f1']:.4f}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=int, nargs="+", required=True, help="the baseline side's experiment numbers")
    ap.add_argument("--new", type=int, nargs="+", required=True, help="the new side's, same seeds in the same order")
    ap.add_argument("--label", required=True, help="the output's name: compare_<label>.txt")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--rng-seed", type=int, default=RNG_SEED)
    ap.add_argument("--cache", type=Path, default=CACHE, help=f"the DVC cache's files/md5 (default {CACHE})")
    ap.add_argument("--prior", type=int, nargs="+", default=[],
                    help=f"runs without {NICARAGUA} to list beside section 7, unpaired")
    args = ap.parse_args(argv)
    text = run(args.base, args.new, args.label, args.boot, args.rng_seed, args.cache, args.prior)
    dst = OUT_DIR / f"compare_{args.label}.txt"
    dst.write_text(text)
    print(text, end="")
    print(f"Wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
