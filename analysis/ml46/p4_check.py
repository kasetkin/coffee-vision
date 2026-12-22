"""ML-46 P4: the checks between the night's runs (analysis/ml46/night.sh); each exits 1 when it does not hold.

    python -m analysis.ml46.p4_check speedup CPU.json CARD.json      # seconds an epoch, at least 2x (R8)
    python -m analysis.ml46.p4_check seg A.json B.json               # same model, same history: a repeat, a resume
    python -m analysis.ml46.p4_check slot A.pt B.pt                  # same decoder and optimizer after an epoch
    python -m analysis.ml46.p4_check head DIR_A DIR_B [--report]     # same heads and predictions; --report: the gap
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch


def tensors(x, at: str = "") -> dict:
    """Every tensor and number in nested dicts and lists, by its path."""
    if isinstance(x, dict):
        return {k: v for a, b in x.items() for k, v in tensors(b, f"{at}/{a}").items()}
    if isinstance(x, list | tuple):
        return {k: v for i, b in enumerate(x) for k, v in tensors(b, f"{at}/{i}").items()}
    return {at: x}


def same(a: dict, b: dict) -> list[str]:
    """The paths at which two tensor dicts differ by a bit."""
    return sorted(set(a) ^ set(b)) + [k for k in a.keys() & b.keys()
                                      if not (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k])]


def verdict(what: str, differ: list[str], n: int) -> bool:
    print(f"{what}: {n} values compared, " + ("identical" if not differ else f"DIFFER at {differ[:5]}"), flush=True)
    return n > 0 and not differ


def speedup(cpu: str, card: str) -> bool:
    s = [statistics.mean(h["seconds"] for h in json.loads(Path(p).read_text())["history"] if h["epoch"])
         for p in (cpu, card)]
    print(f"segmenter: {s[0] / 60:.1f} min an epoch on the CPU, {s[1] / 60:.1f} on the card: {s[0] / s[1]:.2f}x "
          "(2x needed)", flush=True)
    return s[0] >= 2 * s[1]


def seg(a: str, b: str) -> bool:
    ha, hb = ([{k: v for k, v in h.items() if k != "seconds"} for h in json.loads(Path(p).read_text())["history"]]
              for p in (a, b))
    ta, tb = (tensors(torch.load(Path(p).with_suffix(".pt"), map_location="cpu", weights_only=True)) for p in (a, b))
    ok = verdict("history", same(tensors(ha), tensors(hb)), len(tensors(ha)))
    return verdict("chosen decoder", same(ta, tb), len(ta)) and ok


def slot(a: str, b: str) -> bool:
    sa, sb = (torch.load(p, map_location="cpu", weights_only=False) for p in (a, b))
    ta, tb = (tensors({k: s[k] for k in ("epoch", "decoder", "optimizer")}) for s in (sa, sb))
    return verdict(f"state after epoch {sa['epoch']}", same(ta, tb), len(ta))


def head(a: str, b: str, report: bool) -> bool:
    ok = True
    for name in ("model.pt", "model_unaugmented.pt"):
        ta, tb = (tensors(torch.load(Path(d) / name, map_location="cpu", weights_only=False)) for d in (a, b))
        ok &= verdict(name, same(ta, tb), len(ta))
    for split in ("val", "test"):
        ra, rb = (list(csv.DictReader((Path(d) / f"predictions_{split}.csv").open())) for d in (a, b))
        gaps, changed = [], 0
        for x, y in zip(ra, rb, strict=True):
            changed += any(x[k] != y[k] for k in x if "pred" in k and "prob" not in k)
            for k in x:
                try:
                    gaps.append(abs(float(x[k]) - float(y[k])))
                except ValueError:
                    pass
        print(f"{split}: {len(ra)} patches, {changed} with another answer; largest difference in any number "
              f"{np.max(gaps):.2e}", flush=True)
        ok &= ra == rb
    for d in (a, b):
        m = json.loads((Path(d) / "metrics.json").read_text())["arms"]
        print(f"  {d}: " + ", ".join(f"{arm} val {r['splits']['val']['macro_f1']:.6f} test "
                                     f"{r['splits']['test']['macro_f1']:.6f}" for arm, r in m.items()), flush=True)
    return ok or report


def main(argv: list[str]) -> int:
    report = "--report" in argv
    what, a, b = [x for x in argv if x != "--report"]
    ok = head(a, b, report) if what == "head" else {"speedup": speedup, "seg": seg, "slot": slot}[what](a, b)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
