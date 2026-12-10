"""The owner's ML-5 review page (ticket ML-5 P6; D14, D19, D22, D23): labelling sessions over the segmenter
dataset with g/r point corrections, and the blind paired mode for P10.

Labelling (P7, P9):

    python -m coffeecv.seg_review label --session pass4 --proposer xl0_v3 --redraw xl0_v3 --carry pass3
    python -m coffeecv.seg_review status --session pass4      # labels.csv and the report: by round, drops, per source

then open http://localhost:8765 (VS Code forwards the port; else --host 0.0.0.0 and the container's IP, as
review_masks says). `label` first prepares what the session needs, resumably: the proposer's round-1 mask of
every training and validation positive (whole-image box, params.yaml seg_mask_select), the empty label of
every training and validation negative (never shown, D14), and each positive's encoding by the redraw model,
stored once, so that a redraw reruns only the decoder (D19). The proposer and the redraw model are arguments
(pass 1 took ML-2's ft_s123 and pretrained L0, D19; pass 3 XL0-v2 for both), recorded in the session file; a
resume with other models is refused.

A session can start from an earlier one (ticket ML-6 D3 (a)):

    python -m coffeecv.seg_review label --session pass4 --proposer xl0_v3 --redraw xl0_v3 --carry pass3

Every photo pass3 accepted, with the same sha256, keeps its verdicts and masks, copied into pass4 and marked
`carried_from`; the page shows only the rest (pass3's drops and the photos new since), and only they are
encoded. A photo renamed since (bytes unchanged) is found by its sha256 and carries its label too, under its new
path, its verdicts marked `carried_from_path` (the owner, 2026-11-03; until then a label was matched by path).

Or a session can re-review an earlier one's labels (the owner, 2026-10-25):

    python -m coffeecv.seg_review label --session pass7 --proposer xl0_v4 --redraw xl0_v4 --recheck pass6

Every positive is shown: a photo pass6 accepted, with the same sha256, starts from its pass6 label as round 1,
with the points and fence that drew it; accept keeps it, and after a decline the new points add to those. The
others start from the proposer's mask.

A session labels the training and validation splits unless it names its own (ticket ML-40 P2, D11):

    python -m coffeecv.seg_review label --session test1 --splits test --proposer xl0_v7r_s123 --redraw xl0_v7r_s123

labels the test split's positives (and writes its negatives' empty labels), apart from every training session:
--splits is train,validation or test, never a mix, recorded in the session file's splits (a file without them
has train,validation), and a resume with others is refused, as with other models; an omitted --splits keeps a
resumed session's own. --carry and --recheck refuse an earlier session, or label set, holding another split. A test
session's labels.csv has the same columns, and seg_finetune refuses it (and any photo the dataset puts in test).

Or a re-review of only the photos new since a segmenter's training session (the owner, 2026-11-04):

    python -m coffeecv.seg_review label --session pass15 --proposer xl0_v6_s42 --redraw xl0_v6_s42 \
        --recheck pass14 --since pass10

A photo pass10 accepted (by sha256: what xl0_v6_s42 trained on) keeps its pass14 label, carried and unshown;
every other positive is rechecked as above. pass14 is a label set, not a session (scripts/make_pass14.py wrote its labels.csv and
masks, no session file or verdicts): --recheck and --carry read such a set's accepted labels, each as round 1 with the
points, fence and strokes that drew it, and a carried one's verdict records its round there (carried_round). Every positive is encoded. `status` counts carried labels apart. pass3 is the one session left in the repo (pass1 and pass2, with
XL0-v1 and v2, went on 2026-10-21): it holds its own copies of what it carried from pass2.

On the page: A accepts the mask; D (or 1-5, with a reason) declines it. After a decline, hold g and left-click
for an include point (green), r and left-click for an exclude point (red); U or Backspace undoes the last
point; Enter redraws: the redraw model draws the whole-image box plus every point so far through the multi3
output (D23), and that mask is the next round's, judged again. Hold b and drag for a fence (ticket ML-9 P1): the
redrawn mask is cut to that rectangle. It is not a prompt: XL0-v3 ignores a box smaller than the photo (half of its
mask fell outside a half box, on 10 accepted photos), so the fence bounds the mask after the model. A fence alone
redraws; U undoes it like a point. Hold e and drag to erase the mask, w to fill it (ticket ML-11), with a round
brush whose radius the right panel sets in screen pixels; each stroke is recorded with its path in fractions of the
photo and its radius in photo pixels, shows as a light red (e) or light green (w) tint, before Enter and after,
and is painted after the model and the fence, at full resolution. Strokes alone redraw, carry to later rounds like
points, and U undoes them in the order made. Until it is judged, more points and another
Enter replace it. A plain click opens the spot at full resolution; Space toggles the outline. A photo still
declined in its session's last round is dropped, the reason logged (D14). Each session file records its rounds:
7 for a session started since 2026-10-24 (ADR 0030), 3 (D14's) for one whose file has none (pass1-pass4).

Blind paired (P10, D22):

    python -m coffeecv.seg_review paired --session <name> --masks data/seg_masks_ml19/<old> data/seg_masks_ml19/<new>

Each test positive's two masks side by side, left and right drawn at random per photo from params.yaml
seg_paired_seed (or --seed), the model names hidden until every mask is judged; identical masks are judged
once. A/D judge the left mask, J/L the right one. ML-40 D6 (c) shows only the photos whose two masks differ, each
beside the owner's own label from a labelling session, which is shown and not judged:

    python -m coffeecv.seg_review paired --session ml40_d6 --masks data/seg_masks_ml19/xl0_v7r_s123 \
        data/seg_masks_ml40/<best candidate> --labels test1 --below 0.95

Then the report (P10, D22):

    python -m coffeecv.seg_review paired-report --session <name> --masks <v1 dir> <v2 dir> --out <json>

per source (internet positives with the segmenter positives) and overall: both pass, v1 only, v2 only, both
fail, with an exact McNemar p-value on the discordant pairs; and each model's empty and empty-or-tiny masks on
the test negatives (read from the same mask directories, which hold every test photo). Once the owner picks a
model (D20), `--chosen <model>` adds the re-derived tiny-mask threshold (D21).

Storage, as ML-2 D16: verdicts and their points in git, masks DVC-tracked (`dvc add data/ml5_labels/<session>`
when the session is done; .gitignore keeps them out of git from the first click).
    labels/ml5/<session>.session.json        the session's models and outputs
    labels/ml5/<session>.verdicts.jsonl      one row per click: round, mask sha256, the points, fence and strokes
                                             that drew it
    data/ml5_labels/<session>/r<k>/<id>.png  round k's masks (1-bit) + index.csv with their points, fence, strokes
                                             and models (a row from before ML-11 has no strokes column: none)
    data/ml5_labels/<session>/neg/<id>.png   the empty labels of the negatives
    data/ml5_labels/<session>/labels.csv     one row per photo (`status`): accepted, dropped or pending
    labels/ml5/<session>.paired.jsonl        the paired mode's verdicts, side and model per mask
    outputs/ml5_embeddings/                  the stored encodings (not tracked; recomputable)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch
from flask import Flask, abort, jsonify, redirect, request, send_file
from PIL import Image

from coffeecv.config import REPO_ROOT, RunConfig
from coffeecv.canonical_store import load_for_record, load_photo
from coffeecv.review_masks import REASONS, RULE_FILE, jpeg, view_image, zoom_tile
from coffeecv.repo_files import read_csv, rel
from coffeecv.seg_dataset import load_seg_dataset, photo_id, seeded_rng
from coffeecv.seg_review_pages import LABEL_PAGE, PAIRED_PAGE
from coffeecv.segment_beans import THREADS, BeanSegmenter, mask_sha256, named_params

LABELS_DIR = REPO_ROOT / "labels" / "ml5"
MASK_ROOT = REPO_ROOT / "data" / "ml5_labels"
EMBED_ROOT = REPO_ROOT / "outputs" / "ml5_embeddings"
ROUNDS_DEFAULT = 7          # ADR 0030 (owner, 2026-10-24): the rounds a new session gives each photo
LEGACY_ROUNDS = 3           # D14's: a session file without "rounds" was started under it (pass1-pass4)
REDRAW_OUTPUT = "multi3"     # D23: every redraw, in place of ML-2's single-output corrections
LABEL_SPLITS = ("train", "validation")   # a session's splits unless it names its own; a file without the key has them
SESSION_SPLITS = (LABEL_SPLITS, ("test",))   # ML-40 D11: test labels in a session of their own, never mixed
INDEX_FIELDS = ["id", "path", "photo_sha256", "mask_sha256", "height", "width", "area_frac", "pred_iou",
                "include", "exclude", "model", "output", "threads", "weights_sha256", "decoder_sha256", "fence",
                "strokes"]
LABEL_FIELDS = ["id", "path", "photo_sha256", "source", "split", "status", "round", "mask", "mask_sha256",
                "include", "exclude", "reason", "fence", "strokes"]
STROKE_MODES = ("erase", "fill")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def fence_mask(mask: np.ndarray, fence: list[float]) -> np.ndarray:
    """`mask` cut to `fence`, [x0, y0, x1, y1] in fractions of the photo, its corners mapped to pixels as
    `decode_points` maps a point (f * (side - 1)), rounded, both edges inside."""
    h, w = mask.shape
    x0, y0, x1, y1 = (round(f * (s - 1)) for f, s in zip(fence, (w, h, w, h)))
    keep = np.zeros_like(mask)
    keep[y0:y1 + 1, x0:x1 + 1] = True
    return mask & keep


def _fence_of(row: dict | None) -> list[float] | None:
    """A row's fence; rows written before ML-9 have no such column."""
    return json.loads(row["fence"]) if row and row.get("fence") else None


def paint_mask(mask: np.ndarray, strokes: list[dict]) -> np.ndarray:
    """`mask` with the owner's brush `strokes` painted in, in order (ticket ML-11): a fill stroke sets, an erase
    stroke clears, every pixel whose centre lies within `r` photo pixels of its path. The path is [x, y] in
    fractions of the photo, mapped to pixels as `decode_points` maps a point (f * (side - 1)); a path of one
    point paints a disc. Each segment is rasterised in its bounding box only, so a long stroke on a full-size
    photo stays quick."""
    out = mask.copy()
    h, w = out.shape
    for s in strokes:
        r, value = s["r"], s["mode"] == "fill"
        pts = np.asarray(s["path"], float) * (w - 1, h - 1)
        for a, b in zip(pts, pts[1:] if len(pts) > 1 else pts):
            x0, y0 = (max(0, math.floor(min(a[i], b[i]) - r)) for i in (0, 1))
            x1, y1 = (min(side - 1, math.ceil(max(a[i], b[i]) + r)) for i, side in ((0, w), (1, h)))
            if x0 > x1 or y0 > y1:
                continue
            xx = np.arange(x0, x1 + 1, dtype=float)[None, :] - a[0]       # broadcast, not a grid: 2.5x quicker
            yy = np.arange(y0, y1 + 1, dtype=float)[:, None] - a[1]
            dx, dy = b - a
            length2 = dx * dx + dy * dy
            t = np.clip((xx * dx + yy * dy) / length2, 0, 1) if length2 else 0.0
            out[y0:y1 + 1, x0:x1 + 1][(xx - t * dx) ** 2 + (yy - t * dy) ** 2 <= r * r] = value
    return out


def _strokes_of(row: dict | None) -> list[dict]:
    """A row's brush strokes; rows written before ML-11 have no such column, and read as none."""
    return json.loads(row["strokes"]) if row and row.get("strokes") else []


def _save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).convert("1").save(path)


class _LRU:
    """The last `n` values loaded, by key: decoded photos and masks (a 50 MP photo takes a second or two) and
    the redraw model's stored encodings."""

    def __init__(self, n: int):
        self.n, self.d = n, OrderedDict()

    def get(self, key, load: Callable[[], object]):
        if key not in self.d:
            self.d[key] = load()
            while len(self.d) > self.n:
                self.d.popitem(last=False)
        self.d.move_to_end(key)
        return self.d[key]


# ---------------------------------------------------------------- the loop (pure)

class State(NamedTuple):
    status: str            # pending | judge | points | accepted | dropped
    round: int             # the round whose mask the page shows (0 = none yet)
    reason: str | None


def progress(masks: dict[int, str], verdicts: dict[int, dict], rounds: int) -> State:
    """Where a photo is in the loop (D14) of a session of `rounds` rounds. `masks` {round: mask sha256};
    `verdicts` {round: the last verdict on that round's current mask}.

    judge k     round k's mask waits for a verdict
    points k    round k was declined: place points and redraw round k + 1
    accepted k  round k's mask is the label
    dropped n   declined in round n, the last
    pending 0   no round-1 mask yet (not prepared)
    """
    if 1 not in masks:
        return State("pending", 0, None)
    for k in range(1, rounds + 1):
        if k not in masks:
            prev = verdicts[k - 1]
            return State("points", k - 1, prev.get("reason"))
        vk = verdicts.get(k)
        if vk is None:
            return State("judge", k, None)
        if vk["decision"] == "accept":
            return State("accepted", k, None)
    why = verdicts[rounds].get("reason")
    return State("dropped", rounds, f"declined in round {rounds}" + (f": {why}" if why else ""))


# ---------------------------------------------------------------- the models at the session's boundary

def embed_dir(embed_root: Path, weights_sha256: str) -> Path:
    """Where the encodings of `weights_sha256`'s encoder are stored, keyed by the photo's sha256: under canonical/,
    since sessions encode the canonical photo (ticket ML-19 P6). <root>/<weights> holds the originals' encodings,
    made before then; a photo's canonical photo may be turned, so those are never read again."""
    return embed_root / "canonical" / weights_sha256[:16]


class SegDrawer:
    """A segmenter as the session uses it: `propose` (round 1, the serving prompt), and for the redraw model
    `prepare` (encode once and store) and `redraw` (the stored encoding, the box plus points, multi3: D23)."""

    def __init__(self, name: str, embed_root: Path = EMBED_ROOT, mask_select: str | None = None):
        self.name = name
        self.seg = BeanSegmenter(named_params(name, mask_select or RunConfig.from_params_yaml().seg_mask_select))
        self.embed_dir = embed_dir(embed_root, self.seg.weights_sha256)
        self._loaded = _LRU(3)

    @property
    def propose_output(self) -> str:
        return self.seg.p.mask_select

    def info(self) -> dict:
        return {"model": self.name, "weights_sha256": self.seg.weights_sha256,
                "decoder_sha256": self.seg.decoder_sha256 or ""}

    def propose(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        return self.seg.predict_mask(rgb), self.seg.pred_iou

    def _file(self, item: dict) -> Path:
        return self.embed_dir / f"{item['sha256']}.pt"

    def prepare(self, item: dict, rgb: np.ndarray) -> None:
        """Encode the photo once and store it; a write cut short leaves no file under the final name."""
        f = self._file(item)
        if not f.exists():
            self.embed_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.seg.encode(rgb), f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)

    def needs(self, item: dict) -> bool:
        return not self._file(item).exists()

    def redraw(self, item: dict, include: list, exclude: list) -> tuple[np.ndarray, float]:
        self.seg.set_encoding(self._loaded.get(item["sha256"], lambda: torch.load(self._file(item), weights_only=True)))
        return self.seg.decode_points(include, exclude, REDRAW_OUTPUT)


# ---------------------------------------------------------------- a labelling session's files

class LabelSession:
    """A labelling session's photos, masks and verdicts. `entries` are the dataset file's photos; the session
    covers those of its splits, training and validation unless `models` names "splits": ("test",) (ML-40 D11).
    `models` ({"proposer": name, "redraw": name}, optionally "carry": an earlier session, "splits", "rounds") is
    written to the session file on first use and must match it after; omitted splits and rounds keep the file's.

    A carried session (ML-6 D3 (a)) starts from the earlier one: `prepare` copies each photo it accepted, with
    the same sha256 (under the same path, or a renamed photo under its new one: `earlier_items`), into this session, every round's mask, index row and verdict as they were, the verdicts
    marked `carried_from`. Its drops and the photos new to it are the ones the page shows (`shown`).

    A rechecking session (`recheck`: an earlier session; the owner's re-review of every label, 2026-10-25) shows
    every positive instead, or with `since` (an earlier session a segmenter trained on) every positive but those
    `since` accepted, which keep the rechecked session's labels as carried ones: a photo the earlier session accepted, with the same sha256, starts from that label as
    its round-1 mask, to judge again, with the index row that drew it (points, fence, model); the rest start from
    the proposer's. Accept keeps the label; a decline adds points to those that drew it. A session carries or
    rechecks, not both."""

    def __init__(self, name: str, entries: list[dict], models: dict | None, labels_dir: Path = LABELS_DIR,
                 mask_root: Path = MASK_ROOT):
        """`models` None reads them from the session file (a session already started)."""
        self.name = name
        self.entries, self.labels_dir, self.mask_root = entries, labels_dir, mask_root
        self.meta_path = labels_dir / f"{name}.session.json"
        self.verdicts_path = labels_dir / f"{name}.verdicts.jsonl"
        self.mask_dir = mask_root / name
        old = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else None
        if models is None:
            if old is None:
                raise ValueError(f"no session {name}: {rel(self.meta_path)} does not exist")
            models = old
        # ML-40 P2: a session keeps the splits it was started with, like its rounds; a file without them has LABEL_SPLITS.
        self.splits = tuple(models.get("splits") or (old or {}).get("splits") or LABEL_SPLITS)
        if self.splits not in SESSION_SPLITS:
            raise ValueError(f"session {name}: splits {','.join(self.splits)}; a session labels "
                             + " or ".join(",".join(s) for s in SESSION_SPLITS) + ", never test with the others")
        mine = [{**e, "id": photo_id(e["path"])} for e in entries if e["split"] in self.splits]
        self.items = [e for e in mine if e["source"] != "negative"]
        self.negatives = [e for e in mine if e["source"] == "negative"]
        self.carry, self.recheck, self.since = models.get("carry"), models.get("recheck"), models.get("since")
        # A session keeps the rounds it was started with; one started before the file recorded them had D14's 3.
        self.rounds = int(models.get("rounds") or (old.get("rounds", LEGACY_ROUNDS) if old else ROUNDS_DEFAULT))
        if name in (self.carry, self.recheck):
            raise ValueError(f"session {name} cannot carry or recheck itself")
        if self.carry and self.recheck:
            raise ValueError(f"session {name} carries or rechecks an earlier session, not both")
        if self.since and not self.recheck:
            raise ValueError(f"session {name}: --since needs --recheck (the labels to keep come from it)")
        for source in filter(None, (self.carry, self.recheck)):
            if theirs := sorted(set(self.source_splits(source)) - set(self.splits)):
                raise ValueError(f"session {name} labels {','.join(self.splits)}: it cannot carry or recheck "
                                 f"{source}, whose splits hold {','.join(theirs)}")
        meta = {"session": name, "proposer": models["proposer"], "redraw": models["redraw"],
                "redraw_output": REDRAW_OUTPUT, "splits": list(self.splits), "carry": self.carry,
                "recheck": self.recheck, "since": self.since, "rounds": self.rounds}
        if old is not None:
            was = {**old, "rounds": old.get("rounds", LEGACY_ROUNDS), "splits": old.get("splits", list(LABEL_SPLITS))}
            diff = [k for k in meta if was.get(k) != meta[k]]
            if diff:
                raise ValueError(f"session {name} was started with " +
                                 ", ".join(f"{k} {was.get(k)!r}" for k in diff) + f", not {models}")
        else:
            labels_dir.mkdir(parents=True, exist_ok=True)
            self.meta_path.write_text(json.dumps({**meta, "created": _now()}, indent=2) + "\n")
        self._cache: dict[int, tuple] = {}

    def source_splits(self, source: str) -> tuple[str, ...]:
        """The splits an earlier session labels (its file's, LABEL_SPLITS if it has none), or those a label set's rows
        hold; none for a name that is neither (`prepare` finds it missing)."""
        meta = self.labels_dir / f"{source}.session.json"
        if meta.exists():
            return tuple(json.loads(meta.read_text()).get("splits") or LABEL_SPLITS)
        labels = self.mask_root / source / "labels.csv"
        return tuple(sorted({r["split"] for r in read_csv(labels)})) if labels.exists() else ()

    # masks per round
    def mask_path(self, item: dict, k: int) -> Path:
        return self.mask_dir / f"r{k}" / f"{item['id']}.png"

    def _idx(self, k: int) -> dict[str, dict]:
        """Round k's index.csv, re-read when the file changes (several servers or sessions may share it)."""
        f = self.mask_dir / f"r{k}" / "index.csv"
        stamp = (f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None
        if k not in self._cache or self._cache[k][0] != stamp:
            rows = {r["id"]: r for r in read_csv(f)} if stamp else {}
            self._cache[k] = (stamp, rows)
        return self._cache[k][1]

    def _put(self, k: int, item: dict, mask: np.ndarray, iou: float, inc: list, exc: list, info: dict,
             output: str, fence: list[float] | None = None, strokes: list[dict] | None = None) -> None:
        _save_mask(mask, self.mask_path(item, k))
        self._put_row(k, {
            "id": item["id"], "path": item["path"], "photo_sha256": item["sha256"], "mask_sha256": mask_sha256(mask),
            "height": mask.shape[0], "width": mask.shape[1], "area_frac": f"{mask.mean():.4f}",
            "pred_iou": f"{iou:.4f}", "include": json.dumps(inc), "exclude": json.dumps(exc), "model": info["model"],
            "output": output, "threads": torch.get_num_threads(), "weights_sha256": info["weights_sha256"],
            "decoder_sha256": info["decoder_sha256"], "fence": json.dumps(fence) if fence else "",
            "strokes": json.dumps(strokes) if strokes else ""})

    def _put_row(self, k: int, row: dict) -> None:
        """Round k's index.csv with `row` in place of its photo's."""
        index = dict(self._idx(k))
        index[row["id"]] = row
        f = self.mask_dir / f"r{k}" / "index.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w", newline="") as out:
            wr = csv.DictWriter(out, fieldnames=INDEX_FIELDS)
            wr.writeheader()
            wr.writerows(index[i] for i in sorted(index))
        self._cache[k] = ((f.stat().st_mtime_ns, f.stat().st_size), index)

    def row(self, item: dict, k: int) -> dict | None:
        return self._idx(k).get(item["id"])

    def points(self, item: dict, k: int) -> dict:
        r = self.row(item, k)
        return {"include": json.loads(r["include"]), "exclude": json.loads(r["exclude"])} if r else \
            {"include": [], "exclude": []}

    def fence(self, item: dict, k: int) -> list[float] | None:
        return _fence_of(self.row(item, k))

    def strokes(self, item: dict, k: int) -> list[dict]:
        return _strokes_of(self.row(item, k))

    # verdicts
    def verdicts(self) -> dict[tuple[str, int], dict]:
        """{(item, round): the last verdict on that round's current mask}."""
        out = {}
        for r in _read_jsonl(self.verdicts_path):
            cur = self._idx(r["round"]).get(r["item"])
            if cur and cur["mask_sha256"] == r["mask_sha256"]:
                out[(r["item"], r["round"])] = r
        return out

    def state(self, item: dict, verdicts: dict | None = None) -> State:
        verdicts = self.verdicts() if verdicts is None else verdicts
        ks = range(1, self.rounds + 1)
        masks = {k: self._idx(k)[item["id"]]["mask_sha256"] for k in ks if item["id"] in self._idx(k)}
        return progress(masks, {k: verdicts[(item["id"], k)] for k in ks if (item["id"], k) in verdicts}, self.rounds)

    def decide(self, item: dict, decision: str, reason: str | None, reviewer: str) -> State:
        st = self.state(item)
        if st.status == "pending":
            raise _Refused(409, "no mask to judge yet")
        cur = self.row(item, st.round)
        _append_jsonl(self.verdicts_path, {
            "item": item["id"], "path": item["path"], "photo_sha256": item["sha256"], "source": item["source"],
            "split": item["split"], "round": st.round, "mask_sha256": cur["mask_sha256"], "model": cur["model"],
            "output": cur["output"], **self.points(item, st.round), "fence": self.fence(item, st.round),
            "strokes": self.strokes(item, st.round), "decision": decision,
            "reason": None if decision == "accept" else reason, "reviewer": reviewer, "via": "seg_review",
            "ts": _now()})
        return self.state(item)

    def redraw(self, item: dict, include: list, exclude: list, drawer, fence: list[float] | None = None,
               strokes: list[dict] | None = None) -> State:
        """The next round's mask from the box plus `include`/`exclude` (every point so far), cut to `fence` if
        one is drawn, then painted with `strokes` (every brush stroke so far, ticket ML-11 D3), after a decline;
        or a replacement of that mask while it is not judged."""
        strokes = strokes or []
        st = self.state(item)
        if st.status == "points":
            k, base = st.round + 1, st.round
        elif st.status == "judge" and st.round > 1:
            k, base = st.round, st.round
        else:
            raise _Refused(409, f"{st.status} in round {st.round}: decline the mask before redrawing")
        if not include and not exclude and not fence and not strokes:
            raise _Refused(400, "no point, no fence and no stroke")
        side = max(int(self.row(item, base)["height"]), int(self.row(item, base)["width"]))
        if any(s["r"] > side for s in strokes):
            raise _Refused(400, f"strokes: a radius of at most the photo's long side, {side} pixels")
        if ({"include": include, "exclude": exclude}, fence, strokes) == \
                (self.points(item, base), self.fence(item, base), self.strokes(item, base)):
            raise _Refused(400, "no new point, fence or stroke since this mask was drawn")
        mask, iou = drawer.redraw(item, include, exclude)
        if fence:
            mask = fence_mask(mask, fence)
        if strokes:
            mask = paint_mask(mask, strokes)
        self._put(k, item, mask, iou, include, exclude, drawer.info(), REDRAW_OUTPUT, fence, strokes)
        return self.state(item)

    # a carried session
    def carried(self) -> set[str]:
        """The ids whose verdicts were carried from the earlier session."""
        return {r["item"] for r in _read_jsonl(self.verdicts_path) if r.get("carried_from")}

    def shown(self) -> list[dict]:
        """The positives the page shows: all of them, less the carried ones."""
        carried = self.carried()
        return [it for it in self.items if it["id"] not in carried]

    def earlier_items(self, src: "LabelSession") -> Callable[[dict], dict | None]:
        """A lookup of each photo's item in the earlier session `src`, by the photo's sha256 where the path cannot
        tell (the owner, 2026-11-03): the item of the same id when it holds the same photo; else the one item of
        `src` holding this photo whose id the data no longer has, a photo renamed since (bytes unchanged). A photo
        whose bytes match two such items, or none, has no earlier item. A byte copy whose original is still in the
        data never takes the original's label: that id is still in use."""
        ids = {it["id"] for it in self.items}
        renamed: dict[str, list[str]] = defaultdict(list)
        for r in src._idx(1).values():
            if r["id"] not in ids:
                renamed[r["photo_sha256"]].append(r["id"])

        def lookup(it: dict) -> dict | None:
            row = src.row(it, 1)
            if row is not None and row["photo_sha256"] == it["sha256"]:
                return it
            old = renamed.get(it["sha256"], [])
            return {**it, "id": old[0], "path": src.row({"id": old[0]}, 1)["path"]} if len(old) == 1 else None
        return lookup

    def carry_in(self, log: Callable[[str], None] = lambda s: None, source: str | None = None,
                 only: set[str] | None = None) -> None:
        """Copy what the earlier session accepted (`earlier_items`: the same photo by path and sha256, or by sha256
        alone for a renamed photo): each round's mask and index row, then its verdicts, marked carried_from, and a
        renamed photo's verdicts also carried_from_path, its path there; the rows and verdicts name the photo by its
        path now. Its drops and pending photos are not carried. `source` is the earlier session (default the carried
        one) and `only`, if given, the photos' sha256 to carry. Resumable."""
        source = source or self.carry
        if self.is_label_set(source):
            return self._carry_labels(source, only, log)
        src = LabelSession(source, self.entries, None, self.labels_dir, self.mask_root)
        verdicts, done, earlier = src.verdicts(), self.carried(), self.earlier_items(src)
        n = 0
        for it in self.items:
            old = None if it["id"] in done or (only is not None and it["sha256"] not in only) else earlier(it)
            if old is None:
                continue
            st = src.state(old, verdicts)
            if st.status != "accepted":
                continue
            rows = [src.row(old, k) for k in range(1, st.round + 1)]
            if any(r["photo_sha256"] != it["sha256"] for r in rows):
                continue
            for k, r in enumerate(rows, 1):
                self.mask_path(it, k).parent.mkdir(parents=True, exist_ok=True)
                self.mask_path(it, k).write_bytes(src.mask_path(old, k).read_bytes())
                self._put_row(k, {**r, "id": it["id"], "path": it["path"]})
            moved = {"carried_from_path": old["path"]} if old["id"] != it["id"] else {}
            self.verdicts_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.verdicts_path, "a") as f:
                for k in range(1, st.round + 1):
                    f.write(json.dumps({**verdicts[(old["id"], k)], "item": it["id"], "path": it["path"],
                                        "carried_from": source, **moved}) + "\n")
            n += 1
        if n:
            log(f"  carried {n} accepted labels from {source}")

    # an earlier label set: labels.csv and its masks, no session file (scripts/make_pass14.py's pass14)
    def is_label_set(self, name: str) -> bool:
        return not (self.labels_dir / f"{name}.session.json").exists() and \
            (self.mask_root / name / "labels.csv").exists()

    def label_set_lookup(self, name: str) -> Callable[[dict], dict | None]:
        """Each photo's accepted row in the label set `name`, as `earlier_items` finds a session's: the row of the same
        id when it holds the same photo, else the one row holding this photo whose id the data no longer has."""
        rows = [r for r in read_csv(self.mask_root / name / "labels.csv") if r["status"] == "accepted"]
        by_id, ids = {r["id"]: r for r in rows}, {it["id"] for it in self.items}
        renamed: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if r["id"] not in ids:
                renamed[r["photo_sha256"]].append(r)

        def lookup(it: dict) -> dict | None:
            r = by_id.get(it["id"])
            if r is not None and r["photo_sha256"] == it["sha256"]:
                return r
            old = renamed.get(it["sha256"], [])
            return old[0] if len(old) == 1 else None
        return lookup

    def _put_label(self, it: dict, lab: dict, name: str) -> dict:
        """A label set's row as this session's round-1 mask, with the points, fence and strokes that drew it; its
        model is the label set's name."""
        src = Path(lab["mask"]) if Path(lab["mask"]).is_absolute() else REPO_ROOT / lab["mask"]
        mask = np.array(Image.open(src)) > 0
        if mask_sha256(mask) != lab["mask_sha256"]:
            raise ValueError(f"{lab['mask']}: not the mask {name}'s labels.csv records")
        self.mask_path(it, 1).parent.mkdir(parents=True, exist_ok=True)
        self.mask_path(it, 1).write_bytes(src.read_bytes())
        row = {"id": it["id"], "path": it["path"], "photo_sha256": it["sha256"], "mask_sha256": lab["mask_sha256"],
               "height": mask.shape[0], "width": mask.shape[1], "area_frac": f"{mask.mean():.4f}", "pred_iou": "",
               "include": lab["include"] or "[]", "exclude": lab["exclude"] or "[]", "model": name, "output": "",
               "threads": "", "weights_sha256": "", "decoder_sha256": "", "fence": lab["fence"] or "",
               "strokes": lab["strokes"] or ""}
        self._put_row(1, row)
        return row

    def _carry_labels(self, name: str, only: set[str] | None, log: Callable[[str], None]) -> None:
        """carry_in from a label set: each accepted label, as round 1, with an accept verdict marked carried_from and
        carried_round (its round there; a label set keeps no earlier rounds)."""
        lookup, done, n = self.label_set_lookup(name), self.carried(), 0
        for it in self.items:
            lab = None if it["id"] in done or (only is not None and it["sha256"] not in only) else lookup(it)
            if lab is None:
                continue
            row = self._put_label(it, lab, name)
            _append_jsonl(self.verdicts_path, {
                "item": it["id"], "path": it["path"], "photo_sha256": it["sha256"], "source": it["source"],
                "split": it["split"], "round": 1, "mask_sha256": row["mask_sha256"], "model": name, "output": "",
                **self.points(it, 1), "fence": self.fence(it, 1), "strokes": self.strokes(it, 1), "decision": "accept",
                "reason": None, "reviewer": None, "via": "seg_review", "ts": _now(), "carried_from": name,
                "carried_round": int(lab["round"]),
                **({"carried_from_path": lab["path"]} if lab["id"] != it["id"] else {})})
            n += 1
        if n:
            log(f"  carried {n} accepted labels from the label set {name}")

    def trained_on(self) -> set[str]:
        """The sha256 of every photo the `since` session accepted, from its labels.csv (what a fine-tune reads)."""
        f = self.mask_root / self.since / "labels.csv"
        if not f.exists():
            raise FileNotFoundError(f"session {self.since}: no {rel(f)} (`seg_review status --session {self.since}`)")
        return {r["photo_sha256"] for r in read_csv(f) if r["status"] == "accepted"}

    # a rechecking session
    def recheck_in(self, log: Callable[[str], None] = lambda s: None) -> None:
        """Each label the earlier session accepted (`earlier_items`: the same photo by path and sha256, or by sha256
        alone for a renamed photo) as this session's round-1 mask, with the index row that drew it, naming the photo
        by its path now; no verdict. Resumable: a photo with a round-1 mask already keeps it."""
        if self.is_label_set(self.recheck):
            lookup, n = self.label_set_lookup(self.recheck), 0
            for it in self.items:
                lab = None if it["id"] in self._idx(1) else lookup(it)
                if lab is not None:
                    self._put_label(it, lab, self.recheck)
                    n += 1
            if n:
                log(f"  {n} labels of the label set {self.recheck} to judge again")
            return
        src = LabelSession(self.recheck, self.entries, None, self.labels_dir, self.mask_root)
        verdicts, earlier = src.verdicts(), self.earlier_items(src)
        n = 0
        for it in self.items:
            old = None if it["id"] in self._idx(1) else earlier(it)
            if old is None:
                continue
            st = src.state(old, verdicts)
            if st.status != "accepted":
                continue
            row = src.row(old, st.round)
            if row["photo_sha256"] != it["sha256"]:
                continue
            self.mask_path(it, 1).parent.mkdir(parents=True, exist_ok=True)
            self.mask_path(it, 1).write_bytes(src.mask_path(old, st.round).read_bytes())
            self._put_row(1, {**row, "id": it["id"], "path": it["path"]})
            n += 1
        if n:
            log(f"  {n} accepted labels from {self.recheck} to judge again")

    # before the session
    def prepare(self, proposer, redrawer, log: Callable[[str], None] = lambda s: None) -> None:
        """The carried labels (`carry_in`) or the labels to recheck (`recheck_in`), then round-1 masks by
        `proposer` of the photos `shown` that have none, encodings by `redrawer`, and the negatives' empty labels;
        resumable."""
        if self.carry:
            self.carry_in(log)
        if self.since:   # the photos a segmenter trained on keep their labels, unshown; the rest are rechecked
            self.carry_in(log, source=self.recheck, only=self.trained_on())
        if self.recheck:
            self.recheck_in(log)
        out_neg = self.mask_dir / "neg"
        todo = [it for it in self.shown() if it["id"] not in self._idx(1) or redrawer.needs(it)]
        negs = [e for e in self.negatives if not (out_neg / f"{e['id']}.png").exists()]
        t0 = time.perf_counter()
        for n, it in enumerate(todo, 1):
            rgb = self._photo(it)
            if it["id"] not in self._idx(1):
                mask, iou = proposer.propose(rgb)
                self._put(1, it, mask, iou, [], [], proposer.info(), proposer.propose_output)
            redrawer.prepare(it, rgb)
            if n % 10 == 0 or n == len(todo):
                log(f"  prepared {n}/{len(todo)} positives, {time.perf_counter() - t0:.0f} s")
        for e in negs:
            _save_mask(np.zeros(self._photo(e).shape[:2], bool), out_neg / f"{e['id']}.png")
        if negs:
            log(f"  {len(negs)} empty negative labels")

    def _photo(self, e: dict) -> np.ndarray:
        """The entry's canonical photo (ticket ML-19 P6): labels are drawn in the frame the models read."""
        return load_for_record(e["path"], e["sha256"])

    # after
    def labels(self) -> list[dict]:
        """One row per photo (LABEL_FIELDS): accepted (its round's mask), dropped, pending, or negative."""
        verdicts = self.verdicts()
        out = []
        for it in self.items:
            st = self.state(it, verdicts)
            row = self.row(it, st.round) if st.round else None
            acc = st.status == "accepted"
            out.append({"id": it["id"], "path": it["path"], "photo_sha256": it["sha256"], "source": it["source"],
                        "split": it["split"], "status": st.status if st.status in ("accepted", "dropped") else
                        "pending", "round": st.round if acc or st.status == "dropped" else "",
                        "mask": rel(self.mask_path(it, st.round)) if acc else "",
                        "mask_sha256": row["mask_sha256"] if acc else "",
                        "include": row["include"] if acc else "", "exclude": row["exclude"] if acc else "",
                        "reason": st.reason or "", "fence": row.get("fence", "") if acc else "",
                        "strokes": row.get("strokes", "") if acc else ""})
        for e in self.negatives:
            # a negative the dataset gained after `prepare` has no empty label yet: pending, so no reader follows
            # a path to a file never written (ML-40); a resume of `label` writes it
            f = self.mask_dir / "neg" / f"{e['id']}.png"
            ok = f.exists()
            out.append({"id": e["id"], "path": e["path"], "photo_sha256": e["sha256"], "source": e["source"],
                        "split": e["split"], "status": "negative" if ok else "pending", "round": "",
                        "mask": rel(f) if ok else "", "mask_sha256": mask_sha256(np.array(Image.open(f)) > 0) if ok
                        else "", "include": "", "exclude": "",
                        "reason": "D14: negative, empty label" if ok else "negative: empty label not prepared",
                        "fence": "", "strokes": ""})
        return out

    def write_labels(self) -> list[dict]:
        rows = self.labels()
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        with open(self.mask_dir / "labels.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            wr.writeheader()
            wr.writerows(rows)
        return rows


class _Refused(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- the pages' shared parts

class _Photos:
    """The last few decoded photos and masks (two masks a photo in the paired mode)."""

    def __init__(self, n: int = 3):
        self.rgb, self.masks = _LRU(n), _LRU(2 * n)

    def photo(self, path: str) -> np.ndarray:
        return self.rgb.get(path, lambda: load_photo(path))   # canonical, as the masks it shows (ML-19 P6)

    def mask(self, path: Path, sha: str) -> np.ndarray:
        return self.masks.get((str(path), sha), lambda: np.array(Image.open(path)) > 0)


def _points(body: dict, key: str) -> list[list[float]]:
    pts = body.get(key, [])
    ok = isinstance(pts, list) and all(isinstance(p, list) and len(p) == 2 and
                                       all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in p) for p in pts)
    if not ok:
        raise _Refused(400, f"{key}: a list of [x, y] fractions of the photo")
    return [[float(c) for c in p] for p in pts]


def _fence(body: dict) -> list[float] | None:
    fence = body.get("fence")
    if fence is None:
        return None
    ok = (isinstance(fence, list) and len(fence) == 4 and
          all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in fence) and
          fence[0] < fence[2] and fence[1] < fence[3])
    if not ok:
        raise _Refused(400, "fence: [x0, y0, x1, y1] fractions of the photo, x0 < x1 and y0 < y1, or none")
    return [float(c) for c in fence]


def _strokes(body: dict) -> list[dict]:
    """The brush strokes (ticket ML-11): each {"mode": "erase" | "fill", "r": photo pixels, "path": [[x, y], ...]
    fractions of the photo}. The radius's upper bound, the photo's long side, is `LabelSession.redraw`'s check."""
    strokes = body.get("strokes", [])
    def number(c) -> bool:
        return isinstance(c, (int, float)) and not isinstance(c, bool)
    ok = isinstance(strokes, list) and all(
        isinstance(s, dict) and set(s) == {"mode", "r", "path"} and s["mode"] in STROKE_MODES and
        number(s["r"]) and s["r"] > 0 and isinstance(s["path"], list) and len(s["path"]) >= 1 and
        all(isinstance(p, list) and len(p) == 2 and all(number(c) and 0 <= c <= 1 for c in p) for p in s["path"])
        for s in strokes)
    if not ok:
        raise _Refused(400, 'strokes: a list of {"mode": "erase" | "fill", "r": > 0 photo pixels, '
                            '"path": [[x, y], ...] fractions of the photo}')
    return [{"mode": s["mode"], "r": float(s["r"]), "path": [[float(c) for c in p] for p in s["path"]]}
            for s in strokes]


def _decision(body: dict) -> tuple[str, str | None]:
    decision, reason = body.get("decision"), body.get("reason")
    if decision not in ("accept", "decline") or (reason is not None and reason not in REASONS):
        raise _Refused(400, "decision: accept or decline, reason: one of REASONS or none")
    return decision, None if decision == "accept" else reason


def _app() -> Flask:
    app = Flask(__name__)

    @app.errorhandler(_Refused)
    def refused(e: _Refused):
        return jsonify({"error": str(e)}), e.code

    return app


def _image_routes(app: Flask, shown: Callable[..., tuple[np.ndarray, np.ndarray]], view_rule: str,
                  zoom_rule: str) -> None:
    """The photo with its mask outlined (`view_rule`) and a full-resolution tile around ?x=&y= (`zoom_rule`),
    ?outline=0 without the outline; `shown(**the rule's arguments)` gives the (photo, mask)."""
    def outline() -> bool:
        return request.args.get("outline", "1") == "1"

    @app.get(view_rule, endpoint="view")
    def view(**where):
        return send_file(jpeg(view_image(*shown(**where), outline())), mimetype="image/jpeg")

    @app.get(zoom_rule, endpoint="zoom")
    def zoom(**where):
        x, y = float(request.args["x"]), float(request.args["y"])
        return send_file(jpeg(zoom_tile(*shown(**where), x, y, outline())), mimetype="image/jpeg")


# ---------------------------------------------------------------- labelling mode

def create_label_app(session: LabelSession, redrawer, rule: str, reviewer: str = "owner") -> Flask:
    """The labelling page over `session`'s positives, less those carried; `redrawer` draws every redraw
    (SegDrawer in use)."""
    app = _app()
    photos = _Photos()
    lock = threading.Lock()
    items = session.shown()

    def get(i: int) -> dict:
        if not 0 <= i < len(items):
            abort(404)
        return items[i]

    def todo(st: State) -> bool:
        return st.status in ("judge", "points", "pending")

    def next_todo(after: int, verdicts: dict) -> int | None:
        return next((j for j in range(after + 1, len(items)) if todo(session.state(items[j], verdicts))), None)

    @app.get("/")
    def home():
        verdicts = session.verdicts()
        first = next((j for j, it in enumerate(items) if todo(session.state(it, verdicts))), 0)
        return redirect(f"/item/{first}")

    @app.get("/item/<int:i>")
    def page(i: int):
        it = get(i)
        verdicts = session.verdicts()
        st = session.state(it, verdicts)
        counts = Counter(session.state(x, verdicts).status for x in items)
        row = session.row(it, st.round) if st.round else None
        size = session.row(it, 1)
        mine = verdicts.get((it["id"], st.round))
        info = {"i": i, "n": len(items), "item": it["id"], "source": it["source"], "split": it["split"],
                "status": st.status, "round": st.round, "rounds": session.rounds, "reason": st.reason,
                "model": row["model"] if row else None, "mask_sha256": row["mask_sha256"] if row else "",
                "points": session.points(it, st.round) if st.round else {"include": [], "exclude": []},
                "fence": session.fence(it, st.round) if st.round else None,
                "strokes": session.strokes(it, st.round) if st.round else [],
                "width": int(size["width"]) if size else None, "height": int(size["height"]) if size else None,
                "decision": mine["decision"] if mine else None, "accepted": counts["accepted"],
                "dropped": counts["dropped"], "todo": counts["judge"] + counts["points"] + counts["pending"],
                "reasons": REASONS, "session": session.name}
        return LABEL_PAGE.replace("__INFO__", json.dumps(info)).replace("__RULE__", html.escape(rule))

    def shown(i: int) -> tuple[np.ndarray, np.ndarray]:
        it = get(i)
        st = session.state(it)
        if not st.round:
            abort(404)
        return photos.photo(it["path"]), photos.mask(session.mask_path(it, st.round),
                                                     session.row(it, st.round)["mask_sha256"])

    _image_routes(app, shown, "/img/<int:i>/view.jpg", "/img/<int:i>/zoom.jpg")

    def reply(i: int, st: State):
        return jsonify({"status": st.status, "round": st.round, "reason": st.reason,
                        "next": next_todo(i, session.verdicts())})

    @app.post("/decide/<int:i>")
    def decide(i: int):
        it = get(i)
        decision, reason = _decision(request.get_json(force=True))
        with lock:
            return reply(i, session.decide(it, decision, reason, reviewer))

    @app.post("/redraw/<int:i>")
    def redraw(i: int):
        it = get(i)
        body = request.get_json(force=True)
        include, exclude, fence = _points(body, "include"), _points(body, "exclude"), _fence(body)
        strokes = _strokes(body)
        with lock:
            return reply(i, session.redraw(it, include, exclude, redrawer, fence, strokes))

    return app


# ---------------------------------------------------------------- blind paired mode (D22)

def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two bool masks; 1.0 when both are empty."""
    union = int(np.count_nonzero(a | b))
    return 1.0 if union == 0 else int(np.count_nonzero(a & b)) / union


def paired_items(entries: list[dict], mask_dirs: list[Path], labels: list[dict] | None = None) -> list[dict]:
    """Every test positive with its mask from each of the two `mask_dirs` (seg_predict's layout: index.csv with
    id, path, photo_sha256, mask_sha256, and <id>.png), and the two masks' IoU. A model is named by its directory.

    `labels`, a labelling session's labels.csv rows (ML-40 D6 (c): test1's), give each photo the owner's accepted
    label to show beside the two masks, never judged: {"mask", "mask_sha256"}, or None for a photo the session
    did not accept (dropped), and for every photo without `labels`."""
    if len(mask_dirs) != 2:
        raise ValueError("the paired mode compares two mask sets")
    names = [d.name for d in mask_dirs]
    if names[0] == names[1]:
        raise ValueError(f"two mask sets named {names[0]}")
    indexes = [{r["photo_sha256"]: r for r in read_csv(d / "index.csv")} for d in mask_dirs]
    accepted = {r["photo_sha256"]: r for r in labels or [] if r["status"] == "accepted"}
    out, missing = [], []
    for e in entries:
        if e["split"] != "test" or e["source"] == "negative":
            continue
        masks = []
        for d, name, index in zip(mask_dirs, names, indexes):
            r = index.get(e["sha256"])
            if r is None:
                missing.append(f"{name}: {e['path']}")
                continue
            masks.append({"mask": d / f"{r['id']}.png", "mask_sha256": r["mask_sha256"]})
        if len(masks) == 2:
            identical = masks[0]["mask_sha256"] == masks[1]["mask_sha256"]
            iou = 1.0 if identical else mask_iou(*(np.array(Image.open(m["mask"])) > 0 for m in masks))
            r = accepted.get(e["sha256"])
            label = {"mask": REPO_ROOT / r["mask"], "mask_sha256": r["mask_sha256"]} if r else None
            out.append({"item": photo_id(e["path"]), "path": e["path"], "photo_sha256": e["sha256"],
                        "source": e["source"], "names": names, "masks": masks, "identical": identical,
                        "iou": iou, "label": label})
    if missing:
        raise ValueError(f"{len(missing)} test positives have no mask in " + "; ".join(missing[:5]))
    return out


def differing(items: list[dict], below: float) -> list[dict]:
    """The items whose two masks' IoU is below `below` (ML-40 D6 (c): 0.95), in order."""
    return [it for it in items if it["iou"] < below]


def paired_sides(photo_sha256: str, seed: int) -> tuple[int, int]:
    """(left, right) as indexes into the two mask sets, drawn per photo from `seed` (D22)."""
    flip = seeded_rng(seed, photo_sha256).random() < 0.5
    return (1, 0) if flip else (0, 1)


def shown_sides(it: dict, seed: int) -> dict[str, list[int]]:
    """{side: the mask sets it shows}: left and right, or both when the masks are identical (judged once)."""
    if it["identical"]:
        return {"both": [0, 1]}
    left, right = paired_sides(it["photo_sha256"], seed)
    return {"left": [left], "right": [right]}


def paired_decisions(items: list[dict], decisions_path: Path, seed: int) -> dict[tuple[str, str], dict]:
    """{(item, side): the last verdict on the mask that side shows now}."""
    by_item = {it["item"]: it for it in items}
    out = {}
    for r in _read_jsonl(decisions_path):
        it = by_item.get(r["item"])
        if not it:
            continue
        sides = shown_sides(it, seed)
        if r["side"] in sides and it["masks"][sides[r["side"]][0]]["mask_sha256"] == r["mask_sha256"]:
            out[(r["item"], r["side"])] = r
    return out


def create_paired_app(items: list[dict], decisions_path: Path, seed: int, rule: str,
                      reviewer: str = "owner") -> Flask:
    app = _app()
    photos = _Photos()
    lock = threading.Lock()

    def get(i: int) -> dict:
        if not 0 <= i < len(items):
            abort(404)
        return items[i]

    def sides(it: dict) -> dict[str, list[int]]:
        return shown_sides(it, seed)

    def current() -> dict[tuple[str, str], dict]:
        return paired_decisions(items, decisions_path, seed)

    def judged(dec: dict) -> tuple[int, int]:
        total = sum(len(sides(it)) for it in items)
        return sum(1 for it in items for s in sides(it) if (it["item"], s) in dec), total

    def complete(dec: dict) -> bool:
        done, total = judged(dec)
        return done == total

    def reveal_table() -> dict:
        dec = current()
        return {"models": items[0]["names"] if items else [],
                "sides": {it["item"]: {s: [it["names"][k] for k in ks] for s, ks in sides(it).items()} for it in items},
                "verdicts": {it["item"]: {it["names"][k]: dec[(it["item"], s)]["decision"]
                                          for s, ks in sides(it).items() for k in ks} for it in items}}

    @app.get("/")
    def home():
        dec = current()
        first = next((j for j, it in enumerate(items) if any((it["item"], s) not in dec for s in sides(it))), 0)
        return redirect(f"/item/{first}")

    @app.get("/item/<int:i>")
    def page(i: int):
        it = get(i)
        dec = current()
        done, total = judged(dec)
        info = {"i": i, "n": len(items), "item": it["item"], "source": it["source"], "identical": it["identical"],
                "sides": list(sides(it)), "decisions": {s: (dec[(it["item"], s)]["decision"]
                                                            if (it["item"], s) in dec else None) for s in sides(it)},
                "judged": done, "total": total, "complete": done == total, "reasons": REASONS,
                "revealed": ({s: [it["names"][k] for k in ks] for s, ks in sides(it).items()}
                             if done == total else None),
                "label": it.get("label") is not None}
        return PAIRED_PAGE.replace("__INFO__", json.dumps(info)).replace("__RULE__", html.escape(rule))

    def shown(i: int, side: str) -> tuple[np.ndarray, np.ndarray]:
        it = get(i)
        if side == "label" and it.get("label") is not None:      # the owner's label, shown and never judged
            return photos.photo(it["path"]), photos.mask(it["label"]["mask"], it["label"]["mask_sha256"])
        if side not in sides(it):
            abort(404)
        m = it["masks"][sides(it)[side][0]]
        return photos.photo(it["path"]), photos.mask(m["mask"], m["mask_sha256"])

    _image_routes(app, shown, "/img/<int:i>/<side>.jpg", "/img/<int:i>/<side>/zoom.jpg")

    @app.post("/decide/<int:i>")
    def decide(i: int):
        it = get(i)
        body = request.get_json(force=True)
        decision, reason = _decision(body)
        side = body.get("side")
        if side not in sides(it):
            raise _Refused(400, f"side: one of {list(sides(it))} for this photo")
        ks = sides(it)[side]
        with lock:
            _append_jsonl(decisions_path, {
                "item": it["item"], "path": it["path"], "photo_sha256": it["photo_sha256"], "source": it["source"],
                "side": side, "models": [it["names"][k] for k in ks], "mask_sha256": it["masks"][ks[0]]["mask_sha256"],
                "decision": decision, "reason": reason, "seed": seed, "reviewer": reviewer, "via": "seg_review",
                "ts": _now()})
            dec = current()
        nxt = next((j for j in range(i + 1, len(items))
                    if any((items[j]["item"], s) not in dec for s in sides(items[j]))), None)
        this_done = all((it["item"], s) in dec for s in sides(it))
        return jsonify({"ok": True, "next": nxt, "photo_done": this_done, "complete": complete(dec)})

    @app.get("/reveal")
    def reveal():
        if not complete(current()):
            raise _Refused(403, "the model names are shown once every mask is judged")
        return jsonify(reveal_table())

    return app


# ---------------------------------------------------------------- after a session

# ---------------------------------------------------------------- P10's paired report (D22)

def paired_verdicts(items: list[dict], decisions_path: Path, seed: int) -> dict[str, dict[str, bool]]:
    """{item: {model: accepted}} once every mask is judged; an identical pair's one verdict counts for both."""
    dec = paired_decisions(items, decisions_path, seed)
    missing = [(it["item"], s) for it in items for s in shown_sides(it, seed) if (it["item"], s) not in dec]
    if missing:
        raise ValueError(f"{len(missing)} masks not judged yet, e.g. {missing[0]}")
    return {it["item"]: {it["names"][k]: dec[(it["item"], s)]["decision"] == "accept"
                         for s, ks in shown_sides(it, seed).items() for k in ks} for it in items}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs: binomial(b + c, 1/2), doubled tail."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


PAIRED_GROUPS = {"pool": "pool", "segmenter_positive": "segmenter_positive",
                 "internet_positive": "segmenter_positive"}    # D22: internet positives count with them


def paired_report(items: list[dict], verdicts: dict[str, dict[str, bool]],
                  neg_masks: dict[str, list[tuple[str, np.ndarray]]], min_area_frac: float) -> dict:
    """D22: per source and overall, both pass / first only / second only / both fail, and the exact McNemar
    p-value on the discordant pairs; each model's empty and empty-or-tiny masks on the test negatives (the
    D18 rule: no pixel, or an area under `min_area_frac`), overall and per batch (ML-6 R1, D6; per "batch / tag"
    until ML-8 D9): `neg_masks` {model: [(batch, mask)]}. Models in the items' order."""
    names = items[0]["names"]
    counts: dict[str, Counter] = {}
    for it in items:
        a, b = (verdicts[it["item"]][n] for n in names)
        key = "both pass" if a and b else f"{names[0]} only" if a else f"{names[1]} only" if b else "both fail"
        for group in (PAIRED_GROUPS[it["source"]], "overall"):
            counts.setdefault(group, Counter())[key] += 1
    out = {"models": names, "min_area_frac": min_area_frac, "groups": {}, "negatives": {}}
    for group in ("pool", "segmenter_positive", "overall"):
        c = counts.get(group, Counter())
        b, d = c[f"{names[0]} only"], c[f"{names[1]} only"]
        n = sum(c.values())
        out["groups"][group] = {
            "n": n, "both pass": c["both pass"], f"{names[0]} only": b, f"{names[1]} only": d,
            "both fail": c["both fail"], f"{names[0]} pass": c["both pass"] + b, f"{names[1]} pass": c["both pass"] + d,
            "mcnemar_p": mcnemar_exact(b, d)}
    def rates(masks: list[np.ndarray]) -> dict:
        return {"n": len(masks), "empty": sum(not m.any() for m in masks),
                "empty_or_tiny": sum(bool(not m.any() or m.mean() < min_area_frac) for m in masks)}

    for name in names:
        by_batch: dict[str, list[np.ndarray]] = {}
        for batch, m in neg_masks[name]:
            by_batch.setdefault(batch, []).append(m)
        out["negatives"][name] = {**rates([m for _, m in neg_masks[name]]),
                                  "by_batch": {k: rates(v) for k, v in sorted(by_batch.items())}}
    return out


def tiny_threshold(items: list[dict], verdicts: dict[str, dict[str, bool]], model: str, areas: dict[str, float],
                   old: float) -> dict:
    """D21, ML-2 D18's rule on the new test split: half the smallest area (mask pixels / photo pixels) among the
    chosen model's test-positive masks the owner accepted; and which test positives of that model fall under the
    old and the new value (empty masks included). `areas` {item: area} for that model's masks. An accepted empty
    mask (a photo the owner judged to hold no pile, the accept rule's point 4) sets nothing: half of 0 would let
    every speck crop (XL0-v5, 2026-10-26)."""
    accepted = [areas[it["item"]] for it in items if verdicts[it["item"]][model]]
    sized = [a for a in accepted if a > 0]
    new = round(0.5 * min(sized), 6) if sized else None
    under = lambda t: [it["path"] for it in items if t is not None and areas[it["item"]] < t]  # noqa: E731
    return {"model": model, "rule": "half the smallest accepted non-empty test-positive mask (ML-2 D18, ML-5 D21)",
            "from_n_accepted": len(sized), "accepted_empty": len(accepted) - len(sized), "old": old, "new": new,
            "under_old": under(old), "under_new": under(new)}


def print_paired_report(rep: dict) -> None:
    a, b = rep["models"]
    print(f"test positives, judged blind and paired (D22): {a} vs {b}")
    for group, c in rep["groups"].items():
        print(f"  {group:20s} n={c['n']:3d}  both pass {c['both pass']:3d}  {a} only {c[f'{a} only']:2d}  "
              f"{b} only {c[f'{b} only']:2d}  both fail {c['both fail']:2d}  |  {a} {c[f'{a} pass']}/{c['n']}  "
              f"{b} {c[f'{b} pass']}/{c['n']}  |  exact McNemar p = {c['mcnemar_p']:.3g}")
    print(f"test negatives, empty / empty or tiny (area < {rep['min_area_frac']:g}):")
    for name, c in rep["negatives"].items():
        print(f"  {name:20s} {c['empty']}/{c['n']} empty, {c['empty_or_tiny']}/{c['n']} empty or tiny")
        for batch, b in c["by_batch"].items():
            print(f"    {batch:48s} {b['empty']}/{b['n']} empty, {b['empty_or_tiny']}/{b['n']} empty or tiny")
    if t := rep.get("tiny_threshold"):
        empty = f" ({t['accepted_empty']} accepted empty, not counted)" if t.get("accepted_empty") else ""
        print(f"tiny-mask threshold (D21) from {t['model']}'s {t['from_n_accepted']} accepted test positives{empty}: "
              f"new {t['new']}, old {t['old']}; test positives under old {len(t['under_old'])}, "
              f"under new {len(t['under_new'])}")
        for path in sorted(set(t["under_old"]) | set(t["under_new"])):
            which = [name for name in ("old", "new") if path in t[f"under_{name}"]]
            print(f"  under {' and '.join(which)}: {path}")


def report(rows: list[dict], carried: set[str] = frozenset(), *, rounds: int) -> dict:
    """P7's report: accepted by round, dropped and why, per source. Labels `carried` (ids, ML-6 D3 (a)) count
    apart: as carried_r<k> per source and in `carried`, not in accepted_by_round, which counts this session's."""
    pos = [r for r in rows if r["source"] != "negative"]
    negs = [r for r in rows if r["source"] == "negative"]
    new = [r for r in pos if r["id"] not in carried]
    by_round = Counter(int(r["round"]) for r in new if r["status"] == "accepted")
    by_source: dict[str, Counter] = {}
    for r in pos:
        kind = "carried" if r["id"] in carried else "accepted"
        by_source.setdefault(r["source"], Counter())[
            f"{kind}_r{r['round']}" if r["status"] == "accepted" else r["status"]] += 1
    return {"photos": len(pos), "negatives": len(negs),
            "negatives_pending": sum(r["status"] == "pending" for r in negs),
            "status": dict(Counter(r["status"] for r in pos)),
            "carried": len(pos) - len(new),
            "accepted_by_round": {f"r{k}": by_round.get(k, 0) for k in range(1, rounds + 1)},
            "by_source": {s: dict(sorted(c.items())) for s, c in sorted(by_source.items())},
            "dropped": [{"path": r["path"], "source": r["source"], "reason": r["reason"]}
                        for r in pos if r["status"] == "dropped"]}


def print_report(rep: dict) -> None:
    print(f"{rep['photos']} positives + {rep['negatives']} negatives (empty labels)")
    if rep.get("negatives_pending"):
        print(f"  negatives without an empty label yet: {rep['negatives_pending']} (resume `label` to write them)")
    print(f"  status: {rep['status']}")
    if rep["carried"]:
        print(f"  carried from the earlier session: {rep['carried']}")
    print(f"  accepted by round{' (not carried)' if rep['carried'] else ''}: {rep['accepted_by_round']}")
    for s, c in rep["by_source"].items():
        print(f"    {s:20s} {c}")
    for d in rep["dropped"]:
        print(f"  dropped: {d['path']} ({d['source']}): {d['reason']}")


def accepted_labels(session: str, mask_root: Path = MASK_ROOT) -> list[dict]:
    """The accepted labels of a session's labels.csv (written by `status`): path, round, mask, points, fence and
    brush strokes."""
    f = mask_root / session / "labels.csv"
    if not f.exists():
        raise ValueError(f"{rel(f)} missing: run `python -m coffeecv.seg_review status --session {session}`")
    return [{**r, "round": int(r["round"]), "include": json.loads(r["include"]), "exclude": json.loads(r["exclude"]),
             "fence": _fence_of(r), "strokes": _strokes_of(r)} for r in read_csv(f) if r["status"] == "accepted"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="prepare and serve a labelling session")
    lab.add_argument("--proposer", required=True, help="round 1's segmenter (pass 3: xl0_v2)")
    lab.add_argument("--redraw", required=True, help="the segmenter that redraws from points (pass 3: xl0_v2)")
    lab.add_argument("--carry", default=None,
                     help="an earlier session whose accepted labels this one keeps (ML-6 D3 (a)); default none")
    lab.add_argument("--recheck", default=None,
                     help="an earlier session whose accepted labels this one shows again, each as its round-1 mask "
                          "(the owner's re-review, 2026-10-25); default none")
    lab.add_argument("--since", default=None,
                     help="with --recheck: an earlier session whose accepted photos (by sha256) a segmenter trained "
                          "on; those keep the rechecked session's labels unshown, and only the rest are shown "
                          "(the owner, 2026-11-04); default none")
    lab.add_argument("--splits", default=None, type=lambda s: tuple(s.split(",")),
                     help="the dataset splits the session labels: train,validation or test, never mixed (ML-40 D11); "
                          "default a new session's train,validation, a resumed one's own")
    lab.add_argument("--prepare-only", action="store_true", help="prepare, then exit without serving")
    st = sub.add_parser("status", help="write the session's labels.csv and print the report")
    st.add_argument("--out", type=Path, help="also write the report as JSON")
    par = sub.add_parser("paired", help="the blind paired review of two mask sets on the test positives (D22)")
    par.add_argument("--masks", nargs=2, type=Path, required=True, metavar="DIR",
                     help="two mask directories (index.csv + <id>.png), each named by its model")
    par.add_argument("--seed", type=int, default=None, help="side draw (default: params.yaml seg_paired_seed)")
    par.add_argument("--labels", help="a labelling session (ML-40: test1) whose accepted label of each photo is "
                                      "shown beside the two masks, not judged")
    par.add_argument("--below", type=float, default=None,
                     help="only the photos whose two masks' IoU is below this (ML-40 D6 (c): 0.95)")
    prep = sub.add_parser("paired-report", help="P10's paired counts, McNemar test and test-negative rates (D22)")
    prep.add_argument("--masks", nargs=2, type=Path, required=True, metavar="DIR", help="as for paired, same order")
    prep.add_argument("--seed", type=int, default=None, help="as for paired")
    prep.add_argument("--out", type=Path, help="also write the report as JSON")
    prep.add_argument("--chosen", help="the model the owner picks (D20): re-derive the tiny-mask threshold (D21)")
    for p in (lab, st, par, prep):
        p.add_argument("--session", required=True, help="the session's name, e.g. pass4")
    for p in (lab, par):
        p.add_argument("--reviewer", default="owner")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 if VS Code does not forward localhost")
    args = ap.parse_args(argv)
    entries = load_seg_dataset()
    rule = RULE_FILE.read_text().strip()
    if args.command == "status":
        session = LabelSession(args.session, entries, None)
        rep = report(session.write_labels(), session.carried(), rounds=session.rounds)
        print_report(rep)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n")
        return
    if args.command == "paired-report":
        cfg = RunConfig.from_params_yaml()
        seed = cfg.seg_paired_seed if args.seed is None else args.seed
        dirs = [d if d.is_absolute() else REPO_ROOT / d for d in args.masks]
        items = paired_items(entries, dirs)
        verdicts = paired_verdicts(items, LABELS_DIR / f"{args.session}.paired.jsonl", seed)
        batch_of = {e["path"]: e["batch"] for e in entries if e["source"] == "negative"}
        neg_masks = {d.name: [(batch_of[r["path"]], np.array(Image.open(d / f"{r['id']}.png")) > 0)
                              for r in read_csv(d / "index.csv") if r.get("source") == "negative"] for d in dirs}
        rep = paired_report(items, verdicts, neg_masks, cfg.seg_min_area_frac)
        if args.chosen:
            k = items[0]["names"].index(args.chosen) if items and args.chosen in items[0]["names"] else None
            if k is None:
                raise SystemExit(f"--chosen {args.chosen}: not one of {items[0]['names'] if items else []}")
            areas = {it["item"]: float((np.array(Image.open(it["masks"][k]["mask"])) > 0).mean()) for it in items}
            rep["tiny_threshold"] = tiny_threshold(items, verdicts, args.chosen, areas, cfg.seg_min_area_frac)
        print_paired_report(rep)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n")
        return
    if args.command == "paired":
        seed = RunConfig.from_params_yaml().seg_paired_seed if args.seed is None else args.seed
        labels = read_csv(MASK_ROOT / args.labels / "labels.csv") if args.labels else None
        items = paired_items(entries, [d if d.is_absolute() else REPO_ROOT / d for d in args.masks], labels)
        path = LABELS_DIR / f"{args.session}.paired.jsonl"
        print(f"{len(items)} test positives, {sum(it['identical'] for it in items)} with identical masks; "
              f"seed {seed}; verdicts -> {rel(path)}")
        if args.below is not None:
            items = differing(items, args.below)
            print(f"{len(items)} of them with masks at IoU below {args.below}")
        if args.labels:
            print(f"{sum(it['label'] is not None for it in items)} shown with {args.labels}'s label")
        create_paired_app(items, path, seed, rule, args.reviewer).run(host=args.host, port=args.port, threaded=True)
        return
    torch.set_num_threads(THREADS)
    session = LabelSession(args.session, entries, {"proposer": args.proposer, "redraw": args.redraw,
                                                   "carry": args.carry, "recheck": args.recheck,
                                                   "since": args.since, "splits": args.splits})
    redrawer = SegDrawer(args.redraw)
    proposer = redrawer if args.proposer == args.redraw else SegDrawer(args.proposer)
    print(f"session {args.session} ({','.join(session.splits)}): {len(session.items)} positives, "
          f"{len(session.negatives)} negatives; "
          f"proposer {args.proposer}, redraw {args.redraw} ({REDRAW_OUTPUT})", flush=True)
    session.prepare(proposer, redrawer, log=lambda s: print(s, flush=True))
    if args.carry:
        print(f"{len(session.shown())} positives to judge, {len(session.carried())} carried from {args.carry}",
              flush=True)
    if args.recheck:
        kept = f"; {len(session.carried())} kept, accepted in {args.since}" if args.since else ""
        print(f"{len(session.shown())} positives to judge again or for the first time ({args.recheck}'s labels "
              f"as round 1){kept}", flush=True)
    if args.prepare_only:
        return
    print(f"verdicts -> {rel(session.verdicts_path)}; masks -> {rel(session.mask_dir)}", flush=True)
    create_label_app(session, redrawer, rule, args.reviewer).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
