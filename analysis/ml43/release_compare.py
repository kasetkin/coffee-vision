"""The two releases' classifiers on the photos neither was trained on: ML-43's dino3b16_segxl0v8_s123 (live from
2026-12-12) against ML-37's dino3b16_segxl0v7r_country_aug8_ml37lin_s123 (live 2026-11-28 to 2026-12-12), the owner's
ask of 2026-12-12. Research only: nothing is refitted or written outside analysis/ml43/ and tmp/ml43_release/.

    python analysis/ml43/release_compare.py measure     # embed exp302's test patches once, apply both heads
    python analysis/ml43/release_compare.py report      # analysis/ml43/release_compare.txt

The photos: exp302's test split (today's pool at seed 123, the new model's own), less every photo in exp293's
training split. exp293 trained on merge_segpool's output at a19d4c8, whose index is gone from the DVC cache and
remote (OPS-37). It is rebuilt by photo name (`old_pool`) from each session's segcrop index at a19d4c8, the two
sessions that grew since (random_date_raccoon, tasty_coffee) as today's crops less the files added after a19d4c8
(labels/ml3/strip_manifest.csv's later rows), less pool_exclude.csv as it was then; it is accepted only if
split_photos_by_class gives exactly exp292-294's archived validation and test photos at seeds 42, 123 and 7.

The patches: both releases serve with xl0_v8 at 0.01745 (the old model by its card's serving block, ML-40 D14), so
both heads read the same crops, today's pool. exp302's test patches are drawn as fit_frozen_head draws them, embedded
once by DINOv3 at the run's 6 threads, and each head applied; the new head must reproduce exp302's archived
predictions_test.csv, which shows the patches are the run's. A photo's answer is the mean of its patches'
probabilities, as serving averages them (ML-40's p6_classifier_check.py). The new model's answer follows its card's
withheld_classes (D13): a photo whose top class is Nicaragua gets no answer, any other its top class.

Both releases are seed 123: a comparison of two shipped heads, not of recipes over seeds (ADR 0002's evidence for the
change is analysis/ml43/compare_xl0v8.txt).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from coffeecv.dataset import CapturePhoto, split_photos_by_class  # noqa: E402

CACHE = REPO / ".dvc" / "cache" / "files" / "md5"
OLD_COMMIT = "a19d4c8"                       # exp292-294's pool: merge_segpool's output then
GROWN = ("random_date_raccoon", "tasty_coffee")   # sessions whose index at OLD_COMMIT is gone
OLD_EXPS = {42: 292, 123: 293, 7: 294}
NEW_EXP = 302
FRAC = {"train": 0.7, "val": 0.15, "test": 0.15}
MODELS = {"old": REPO / "models" / "dino3b16_segxl0v7r_country_aug8_ml37lin_s123.pt",
          "new": REPO / "models" / "dino3b16_segxl0v8_s123.pt"}
WITHHELD = "Nicaragua"
SCRATCH = REPO / "tmp" / "ml43_release"
OUT = Path(__file__).with_name("release_compare.txt")
BOOT, BOOT_SEED = 4000, 20261212


def git_show(path: str) -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(REPO), "show", f"{OLD_COMMIT}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def exp_dir(e: int) -> Path:
    [d] = (REPO / "experiments").glob(f"exp{e}__*")
    return d


def read_rows(e: int, split: str) -> list[dict]:
    with open(exp_dir(e) / f"predictions_{split}.csv", newline="") as f:
        return list(csv.DictReader(f))


def class_ids(e: int) -> list[str]:
    return json.loads((exp_dir(e) / "metrics.json").read_text())["class_ids"]


def class_folders() -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for line in (REPO / "dataset" / "classes.txt").read_text().splitlines():
        fid, rest = line.split(";", 1)
        out[rest.split(",")[0].split(";")[0]].append(fid)
    return out


# ---------------------------------------------------------------- the old pool and its split

def added_since() -> set[str]:
    """Stems of the photos strip_manifest.csv gained after OLD_COMMIT in the grown sessions."""
    import subprocess
    diff = subprocess.run(["git", "-C", str(REPO), "diff", OLD_COMMIT, "HEAD", "--", "labels/ml3/strip_manifest.csv"],
                          check=True, capture_output=True, text=True).stdout
    out = set()
    for line in diff.splitlines():
        if line.startswith("+dataset/") and line[1:].split("/")[1] in GROWN:
            out.add(Path(line[1:].split(",")[0]).stem)
    return out


def old_pool() -> dict[str, set[str]]:
    """{folder id: crop names} of exp292-294's pool, rebuilt as the module docstring says."""
    lock = yaml.safe_load(git_show("dvc.lock"))["stages"]
    sessions = lock["merge_segpool"]["cmd"].split("--sessions")[1].split("--")[0].split()
    excl = {(r["session"], Path(r["file"]).stem) for r in csv.DictReader(git_show("labels/ml3/pool_exclude.csv")
                                                                         .splitlines())}
    added = added_since()
    pool: dict[str, set[str]] = defaultdict(set)
    for s in sessions:
        if s in GROWN:
            rels = [str(p.relative_to(REPO / "data" / "segcropped" / s))
                    for p in (REPO / "data" / "segcropped" / s).rglob("*__cropped.jxl")]
            rels = [r for r in rels if Path(r).name.removesuffix("__cropped.jxl") not in added]
        else:
            md5 = lock[f"segcrop@{s}"]["outs"][0]["md5"]
            rels = [e["relpath"] for e in json.loads((CACHE / md5[:2] / md5[2:]).read_text())]
        for r in rels:
            name = Path(r).name
            if name.endswith("__cropped.jxl") and (s, name.removesuffix("__cropped.jxl")) not in excl:
                pool[r.split("/")[0].split("__")[0].removeprefix("class_")].add(name)
    return pool


def old_splits() -> dict[int, dict[str, set[str]]]:
    """{seed: {split: photo names}} of the rebuilt pool; refuses unless it gives exp292-294's val and test."""
    pool, folders, classes = old_pool(), class_folders(), class_ids(293)
    out: dict[int, dict[str, set[str]]] = {}
    for seed, e in OLD_EXPS.items():
        want = {s: {r["photo"] for r in read_rows(e, s)} for s in ("val", "test")}
        got: dict[str, set[str]] = defaultdict(set)
        for i, c in enumerate(classes):
            photos = [CapturePhoto("pool", n, Path(n)) for f in folders[c] for n in pool[f]]
            for split, ps in split_photos_by_class(photos, seed, i, FRAC).items():
                got[split] |= {p.name for p in ps}
        if any(got[s] != want[s] for s in want):
            raise SystemExit(f"the rebuilt pool does not give exp{e}'s validation and test photos")
        out[seed] = dict(got)
    print(f"old pool rebuilt: {sum(len(out[123][s]) for s in out[123])} photos; exp292-294's val and test reproduced")
    return out


# ---------------------------------------------------------------- measure

def load_head(path: Path):
    import torch
    from torch import nn
    ck = torch.load(path, map_location="cpu", weights_only=True)
    w = ck["head"]["weight"]
    lin = nn.Linear(w.shape[1], w.shape[0])
    lin.load_state_dict(ck["head"])
    return lin, ck


def measure() -> None:
    import torch
    from coffeecv.backbones import build_backbone
    from coffeecv.fit_frozen_head import embed, frozen_config
    from coffeecv.fold_data import build_fold_datasets
    from coffeecv.linear_head import predict
    from coffeecv.metrics import write_predictions_csv
    from coffeecv.transforms import build_eval_transform
    torch.set_num_threads(6)                                # the run's (config.json dino.torch_threads)
    cfg = frozen_config("dinov3_vitb16", 123, False)
    if cfg.seg_min_area_frac != 0.01745:
        raise SystemExit(f"params.yaml's segmenter is not the one both releases serve ({cfg.seg_min_area_frac})")
    t = time.perf_counter()
    fold = build_fold_datasets(cfg, build_eval_transform(cfg.patch_resize), build_eval_transform(cfg.patch_resize),
                               only=("test",))
    if fold.class_ids != class_ids(NEW_EXP):
        raise SystemExit(f"today's classes {fold.class_ids} are not exp{NEW_EXP}'s")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    feats = SCRATCH / "test_features.npz"                   # kept, so a later step's failure does not re-embed
    if feats.exists():
        X, y, ms = np.load(feats)["X"], np.load(feats)["y"], 0.0
    else:
        X, y, ms = embed(fold.test, build_backbone("dinov3_vitb16"), "cls_mean")
        np.savez(feats, X=X, y=y)
    for arm, path in MODELS.items():
        lin, ck = load_head(path)
        if ck["readout"] != "cls_mean":
            raise SystemExit(f"{path.name}: readout {ck['readout']}")
        pred, probs, _ = predict(lin, X)
        k = probs.shape[1]
        if arm == "old" and fold.class_ids[:k] != class_ids(293):
            raise SystemExit(f"exp293's classes {class_ids(293)} are not today's first {k}")
        # The old head's 10 are today's first 10, in order; Nicaragua, which it cannot answer, at probability 0.
        probs = np.pad(probs, ((0, 0), (0, len(fold.class_ids) - k)))
        write_predictions_csv(SCRATCH / f"{arm}.csv", y, pred, fold.class_ids, list(fold.test.meta), probs)
    print(f"{len(fold.test)} test patches, {ms:.0f} ms/patch, {time.perf_counter() - t:.0f} s")
    if not reproduces(SCRATCH / "new.csv", exp_dir(NEW_EXP) / "predictions_test.csv"):
        raise SystemExit("the new head does not reproduce exp302's predictions: the patches are not the run's")
    print("the new head reproduces exp302's predictions_test.csv")


def reproduces(mine: Path, theirs: Path, tol: float = 1e-4) -> bool:
    with open(mine, newline="") as f:
        a = list(csv.DictReader(f))
    with open(theirs, newline="") as f:
        b = list(csv.DictReader(f))
    keys = [k for k in b[0] if k.startswith("p_")]
    return len(a) == len(b) and all(
        (r["photo"], r["true_label"], r["pred_label"]) == (s["photo"], s["true_label"], s["pred_label"])
        and max(abs(float(r[k]) - float(s[k])) for k in keys) <= tol for r, s in zip(a, b))


# ---------------------------------------------------------------- report

def photo_answers(path: Path, withheld: str | None) -> tuple[dict[str, str], dict[str, str], dict[str, list[dict]]]:
    """({photo: true}, {photo: answer, '' for no answer}, {photo: its patch rows})."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [k for k in rows[0] if k.startswith("p_")]
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["photo"]].append(r)
    true, ans = {}, {}
    for p, rs in by.items():
        mean = np.mean([[float(r[k]) for k in keys] for r in rs], axis=0)
        top = keys[int(mean.argmax())].removeprefix("p_")
        true[p], ans[p] = rs[0]["true_label"], ("" if top == withheld else top)
    return true, ans, by


def patch_macro_f1(rows: list[dict], classes: list[str]) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score([r["true_label"] for r in rows], [r["pred_label"] for r in rows], labels=classes,
                          average="macro", zero_division=0))


def report() -> None:
    splits = old_splits()
    old_train, old_val = splits[123]["train"], splits[123]["val"]
    t_new, a_new, rows_new = photo_answers(SCRATCH / "new.csv", WITHHELD)
    t_old, a_old, rows_old = photo_answers(SCRATCH / "old.csv", None)
    classes = class_ids(293)
    role = {p: ("old train" if p in old_train else "old val" if p in old_val else
                "old test" if p in splits[123]["test"] else "new since") for p in t_new}
    lines = [__doc__.split("\n\n")[0].replace("\n", " "), "",
             f"exp{NEW_EXP}'s test split: {len(t_new)} photos; by their place in exp293's split: "
             + ", ".join(f"{k} {v}" for k, v in sorted(Counter(role.values()).items())), ""]

    def block(title: str, keep: set[str]) -> None:
        ps = sorted(p for p in keep if t_new[p] != WITHHELD)
        nic = sorted(p for p in keep if t_new[p] == WITHHELD)
        lines.append(f"{title}: {len(ps)} photos of the 10 countries both answer"
                     + (f" (and {len(nic)} Nicaragua, left out: the old model cannot answer it)" if nic else ""))
        ok_o = np.array([a_old[p] == t_new[p] for p in ps])
        ok_n = np.array([a_new[p] == t_new[p] for p in ps])
        none_n = sum(a_new[p] == "" for p in ps)
        lines.append(f"  photo top-1   old {ok_o.mean():.4f} ({ok_o.sum()}/{len(ps)})   new {ok_n.mean():.4f} "
                     f"({ok_n.sum()}/{len(ps)}; {none_n} given no answer)   change {ok_n.mean() - ok_o.mean():+.4f}")
        po = [r for p in ps for r in rows_old[p]]
        pn = [r for p in ps for r in rows_new[p]]
        f_o, f_n = patch_macro_f1(po, classes), patch_macro_f1(pn, classes)
        rng = np.random.default_rng(BOOT_SEED)
        diffs = []
        for _ in range(BOOT):
            pick = rng.integers(0, len(ps), len(ps))
            bo = [r for i in pick for r in rows_old[ps[i]]]
            bn = [r for i in pick for r in rows_new[ps[i]]]
            diffs.append(patch_macro_f1(bn, classes) - patch_macro_f1(bo, classes))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        lines.append(f"  patch macro-F1 (10 classes)   old {f_o:.4f}   new {f_n:.4f}   change {f_n - f_o:+.4f}, "
                     f"95% photo bootstrap [{lo:+.4f}, {hi:+.4f}] ({BOOT} resamples)")
        lines.append("  per country, photo top-1 old -> new (photos):")
        for c in classes:
            cp = [p for p in ps if t_new[p] == c]
            if cp:
                o = sum(a_old[p] == c for p in cp)
                n = sum(a_new[p] == c for p in cp)
                lines.append(f"    {c:11s} {o:3d} -> {n:3d} of {len(cp):3d}")
        lines.append("  photo top-1 by where the photo stands in exp293's split (old -> new):")
        for r in ("old test", "old val", "new since"):
            rp = [p for p in ps if role[p] == r]
            if rp:
                lines.append(f"    {r:10s} {sum(a_old[p] == t_new[p] for p in rp):3d} -> "
                             f"{sum(a_new[p] == t_new[p] for p in rp):3d} of {len(rp):3d}")
        changed = [p for p in ps if a_old[p] != a_new[p]]
        lines.append(f"  answers that changed: {len(changed)}")
        for p in changed:
            lines.append(f"    {p}: true {t_new[p]}, old {a_old[p]}, new {a_new[p] or 'no answer'}"
                         f"   [{role[p]}]")
        for p in nic:
            lines.append(f"    Nicaragua {p}: new {a_new[p] or 'no answer'}, old {a_old[p]}")
        lines.append("")

    unseen = {p for p in t_new if role[p] != "old train"}
    block("Neither trained on (exp302's test, less exp293's training split)", unseen)
    block("Stricter, also less exp293's validation split (which chose its seed)",
          {p for p in unseen if role[p] != "old val"})
    lines += ["Reading it: the \"new since\" photos are ML-38's intake of 2026-11-25 to 2026-11-28, after exp293 was fitted.",
              "Their shoots' other photos are in exp302's training split (Vietnam 34, Guatemala 59, Ethiopia 22 of that",
              "intake), so they are in-distribution for the new head and never seen by the old one: their gain is the new",
              "photos' coverage, measured optimistically. On the photos both models had held out (\"old test\"), the",
              "two heads are close."]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("measure", "report"))
    args = ap.parse_args(argv)
    measure() if args.step == "measure" else report()


if __name__ == "__main__":
    main()
