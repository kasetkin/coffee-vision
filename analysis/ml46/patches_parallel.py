"""ML-46: are the patches of the threaded MultiPhotoPatchDataset those of the one-by-one loop it replaced?

    git show <commit before>:coffeecv/dataset.py > /tmp/dataset_before.py
    python analysis/ml46/patches_parallel.py old /tmp/dataset_before.py val old_val.json      # the old code
    python analysis/ml46/patches_parallel.py new val new_val.json                             # this checkout's
    python analysis/ml46/patches_parallel.py compare old_val.json new_val.json

Seed 123 at the frozen head's full budget. `old` runs the old class's own _extract_photo one photo at a time in
JOBS processes, each taking every JOBS-th photo, and puts the photos back in order.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coffeecv import fit_frozen_head, fold_data  # noqa: E402

JOBS = 6


def build(split: str):
    cfg = fit_frozen_head.frozen_config("dinov3_vitb16", 123, False)
    return getattr(fold_data.build_fold_datasets(cfg, None, None, only=(split,)), split)


def patches_of(ds, start: int = 0) -> list:
    return [[hashlib.sha256(p.tobytes()).hexdigest(), list(p.shape), repr(m)]
            for p, m in zip(ds._patches[start:], ds._meta[start:], strict=True)]


def old_share(args) -> tuple[list, dict]:
    path, split, k = args
    spec = importlib.util.spec_from_file_location("dataset_before", path)
    before = importlib.util.module_from_spec(spec)
    sys.modules["dataset_before"] = before
    spec.loader.exec_module(before)
    photos, count = [], [0]

    class Share(before.MultiPhotoPatchDataset):
        def _extract_photo(self, *a):
            i, count[0] = count[0], count[0] + 1
            if i % JOBS == k:
                super()._extract_photo(*a)
                photos.append([i, patches_of(self)])
                self._patches.clear()
                self._meta.clear()

    fold_data.MultiPhotoPatchDataset = Share
    return photos, records(build(split))


def records(ds) -> dict:
    return {"pitch": ds.pitch_by_photo, "clamped": ds.n_clamped, "below": ds.n_below_share,
            "fallback": sorted(ds.fallback_photos)}


def main(argv: list[str]) -> int:
    if argv[0] == "compare":
        a, b = (json.loads(Path(p).read_text()) for p in argv[1:])
        same = {k: a[k] == b[k] for k in ("patches", "pitch", "clamped", "below", "fallback")}
        print(f"{len(a['patches'])} and {len(b['patches'])} patches, {len(a['pitch'])} photos; same: {same}; "
              f"{a['seconds']:.0f} s and {b['seconds']:.0f} s")
        return 0 if all(same.values()) and a["patches"] else 1
    t = time.perf_counter()
    if argv[0] == "old":
        path, split, out = argv[1:]
        with multiprocessing.get_context("spawn").Pool(JOBS) as pool:
            shares = pool.map(old_share, [(path, split, k) for k in range(JOBS)])
        rec = {"patches": [p for _, ps in sorted(x for s, _ in shares for x in s) for p in ps],
               "pitch": {k: v for _, r in shares for k, v in r["pitch"].items()},
               "clamped": sum(r["clamped"] for _, r in shares), "below": sum(r["below"] for _, r in shares),
               "fallback": sorted(f for _, r in shares for f in r["fallback"])}
    else:
        split, out = argv[1:]
        ds = build(split)
        rec = {"patches": patches_of(ds), **records(ds)}
    rec["seconds"] = time.perf_counter() - t
    Path(out).write_text(json.dumps(rec))
    print(f"{argv[0]} {split}: {len(rec['patches'])} patches in {rec['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
