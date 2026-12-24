"""Which epoch each candidate checkpoint rule keeps, from the stored per-epoch histories (no training, no photos).

Run from the repo root: python analysis/ml47/checkpoint_rules_offline.py
P and N are each run's validation positives and negatives. The histories hold only the mean IoU on the positives and
the share of negatives under 8.3% of the frame, so lost positives and the 1.745% serving threshold cannot be tested.
"""
import json
from pathlib import Path

RUNS = ["xl0_v7_s42", "xl0_v8_s42", "xl0_v8_s123", "xl0_v8_s7", "xl0_v9_s42"]
PATIENCE = 10


def ema(xs, keep=0.9):
    out = [xs[0]]
    for x in xs[1:]:
        out.append(keep * out[-1] + (1 - keep) * x)
    return out


def centred(xs):
    """Mean of each epoch and its neighbours; the two ends, which have one neighbour, cannot be chosen."""
    return [-1.0] + [sum(xs[i - 1:i + 2]) / 3 for i in range(1, len(xs) - 1)] + [-1.0]


for run in RUNS:
    d = json.loads(Path(f"models/seg/{run}.json").read_text())
    h, roles = d["history"], d["label_set"]["roles"]
    P, N = roles["val"], roles["neg_select"]
    iou, neg = [r["val_miou"] for r in h], [r["neg_select_empty"] for r in h]
    photo = [(P * i + N * n) / (P + N) for i, n in zip(iou, neg)]
    rules = {"current: (IoU + neg) / 2": [(i + n) / 2 for i, n in zip(iou, neg)],
             "photo mean": photo,
             "photo mean, EMA 0.9": ema(photo),
             "photo mean, centred 3": centred(photo),
             "IoU on positives only": iou,
             "last epoch run": None}
    print(f"\n{run}: P={P} N={N}, epochs 0-{h[-1]['epoch']}")
    for name, s in rules.items():
        k = len(h) - 1 if s is None else max(range(len(s)), key=s.__getitem__)
        around = [photo[j] for j in (k - 1, k + 1) if 0 <= j < len(h)]
        print(f"  {name:26s} epoch {h[k]['epoch']:2d}  IoU {iou[k]:.3f}  neg {round(neg[k] * N)}/{N}  "
              f"photo mean {photo[k]:.4f} (neighbours {sum(around) / len(around):.4f})")
    first, second = sorted(photo, reverse=True)[:2]
    print(f"  photo mean's lead over its second-best epoch: {(first - second) * (P + N):.1f} photos")
    for name in ("current: (IoU + neg) / 2", "photo mean"):
        best, stop = 0, None
        for i, x in enumerate(rules[name]):
            best = i if x > rules[name][best] else best
            if i - best >= PATIENCE:
                stop = i
                break
        print(f"  patience {PATIENCE}, {name}: " + (f"stops at {stop}, keeps {best}" if stop else
              f"still running at the last stored epoch, best so far {best}"))
    tail = [abs(a - b) for a, b in zip(photo[1:], photo[2:])]
    tail2 = [abs(a - b) for a, b in zip(rules["current: (IoU + neg) / 2"][1:], rules["current: (IoU + neg) / 2"][2:])]
    m1, m2 = (sorted(v)[len(v) // 2] for v in (tail, tail2))
    print(f"  median jump between epochs from 1: photo mean {m1:.4f}, current {m2:.4f}")
