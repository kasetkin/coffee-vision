"""Ticket ML-43 P1 (D8, D12): the baseline side's scratch pool, today's crops of the photos the review kept.

    python analysis/ml43/scratch_pool.py --rev 921303f --exclude labels/ml3/pool_exclude.csv \\
        --out outputs/ml43/v7r_crops/pool
    python -m coffeecv.fit_frozen_head --pool outputs/ml43/v7r_crops/pool --label v7rcrops ...   # P4

The pool as dvc.lock had it at --rev (merge_segpool's output, data/segcropped/pool), read from the DVC cache, minus
every photo --exclude names: D8's baseline sees the photos the xl0_v8 side sees, and so the same split, with only
the crops differing. Each file is a hard link to its cache object where the file system allows one, else a copy;
the cache's objects are never written. A row naming a photo the pool at --rev already left out (its manifest's
`excluded`) is a no-op; a row naming one of the pool's sessions and no crop in it is refused, as merge_rig refuses
it; rows of other sessions are ignored.

The scratch pool's merge_manifest.json is the one at --rev with the excluded photos taken out of `per_class_counts`
and `images`, every left-out photo in `excluded`, and two keys more: `segmenter`, the segmenter every session's
segcrop_manifest.json at --rev names (sessions that disagree are refused, D12), which fit_frozen_head --pool records
in place of params.yaml's; and `scratch`, where it came from. The --out folder must be named `pool` (the split keys
on the capture dir's basename) and be new or empty. Writes only under --out (gitignored: the crops are DVC data).

Tests: tests/test_ml43_scratch_pool.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from coffeecv.merge_rig import CLASS_DIR_RE, CROP_SUFFIX, read_exclusions  # noqa: E402

POOL = "data/segcropped/pool"
CACHE = REPO / ".dvc" / "cache" / "files" / "md5"
MASK_SUFFIX = "__beanmask.png"
MANIFEST = "merge_manifest.json"


def lock_at(rev: str) -> dict:
    """dvc.lock as committed at `rev`."""
    return yaml.safe_load(subprocess.run(["git", "show", f"{rev}:dvc.lock"], cwd=REPO, check=True,
                                         capture_output=True, text=True).stdout)


def obj(cache: Path, md5: str) -> Path:
    path = cache / md5[:2] / md5[2:]
    if not path.is_file():
        raise SystemExit(f"{md5} is not in the DVC cache at {cache}: `dvc fetch` it first (docs/agents/dvc.md)")
    return path


def out_md5(lock: dict, path: str) -> str:
    """The md5 dvc.lock records for the stage output at `path`."""
    for stage in lock["stages"].values():
        for o in stage.get("outs") or []:
            if o["path"] == path:
                return o["md5"]
    raise SystemExit(f"no stage in dvc.lock outputs {path}")


def listing(cache: Path, md5: str) -> dict[str, str]:
    """A folder's {relpath: md5}, from its .dir object."""
    return {e["relpath"]: e["md5"] for e in json.loads(obj(cache, md5).read_bytes())}


def segmenter(lock: dict, cache: Path, sessions: list[str]) -> dict:
    """The segmenter every session's segcrop_manifest.json names; refused if two differ (D12)."""
    by_session = {}
    for s in sessions:
        files = listing(cache, out_md5(lock, f"data/segcropped/{s}"))
        by_session[s] = json.loads(obj(cache, files["segcrop_manifest.json"]).read_bytes())["segmenter"]
    kinds = {json.dumps(v, sort_keys=True) for v in by_session.values()}
    if len(kinds) != 1:
        groups: dict[str, list[str]] = {}
        for s, v in by_session.items():
            groups.setdefault(f"{v.get('decoder')} at {v.get('min_area_frac')}", []).append(s)
        raise SystemExit("the sessions' crops were cut by more than one segmenter: "
                         + "; ".join(f"{k}: {', '.join(v)}" for k, v in groups.items()))
    return next(iter(by_session.values()))


def build(lock: dict, cache: Path, exclude: set[tuple[str, str, str]], out: Path, rev: str,
          exclude_path: str | None = None) -> dict:
    """Write the scratch pool to `out` (named `pool`, new or empty) and return its merge_manifest.json."""
    if out.name != "pool":
        raise SystemExit(f"--out {out}: must be named 'pool', as {POOL} is, or its photos split otherwise")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out}: not empty; delete it first")
    pool_md5 = out_md5(lock, POOL)
    files = listing(cache, pool_md5)
    manifest = json.loads(obj(cache, files.pop(MANIFEST)).read_bytes())
    sessions = manifest["sessions"]
    seg = segmenter(lock, cache, sessions)

    already = set(manifest.get("excluded") or [])
    by_class_and_crop = {(CLASS_DIR_RE.match(Path(rel).parent.name).group(1), Path(rel).name): rel
                         for rel in files if rel.endswith(CROP_SUFFIX)}
    dropped, unmatched = {}, []
    for s, c, f in sorted(exclude):
        if s not in sessions:
            continue
        key = "/".join((s, c, f))
        rel = by_class_and_crop.get((CLASS_DIR_RE.match(c).group(1), f"{Path(f).stem}{CROP_SUFFIX}"))
        if rel is not None:
            dropped[key] = (s, c, rel)
        elif key not in already:
            unmatched.append(key)
    if unmatched:
        raise SystemExit(f"exclusions match no crop in the pool at {rev}: {', '.join(unmatched)}")
    gone = set()
    for s, c, rel in dropped.values():
        gone |= {rel, rel[:-len(CROP_SUFFIX)] + MASK_SUFFIX}
        manifest["per_class_counts"][CLASS_DIR_RE.match(c).group(1)][s] -= 1
    keep = {rel: md5 for rel, md5 in files.items() if rel not in gone}
    sources = {rel: obj(cache, md5) for rel, md5 in keep.items()}       # every object checked before a write

    linked = 0
    for rel, src in sorted(sources.items()):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
            linked += 1
        except OSError:
            shutil.copy2(src, dst)
    manifest["images"] = sum(rel.endswith(CROP_SUFFIX) for rel in keep)
    manifest["excluded"] = sorted(already | set(dropped))
    manifest["segmenter"] = seg
    manifest["scratch"] = {"built_by": "analysis/ml43/scratch_pool.py (ticket ML-43 D8, D12)", "rev": rev,
                           "pool_md5": pool_md5, "exclude": exclude_path,
                           "excluded_here": sorted(dropped)}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out}: {manifest['images']} photos in {len(manifest['per_class_counts'])} classes from the pool at {rev}, "
          f"{len(dropped)} excluded here; {linked} of {len(keep)} files linked to the cache, the rest copied; "
          f"segmenter {seg.get('decoder')} at {seg.get('min_area_frac')}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", required=True, help="the git revision whose dvc.lock names the pool (921303f in P4)")
    ap.add_argument("--exclude", type=Path, required=True, help="CSV of photos to leave out (pool_exclude.csv)")
    ap.add_argument("--out", type=Path, required=True, help="the scratch pool, a new folder named 'pool'")
    ap.add_argument("--cache", type=Path, default=CACHE, help=f"the DVC cache's files/md5 (default {CACHE})")
    args = ap.parse_args(argv)
    build(lock_at(args.rev), args.cache, read_exclusions(args.exclude), args.out.resolve(), args.rev,
          str(args.exclude))
    return 0


if __name__ == "__main__":
    sys.exit(main())
