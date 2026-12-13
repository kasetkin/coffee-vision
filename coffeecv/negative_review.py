"""A scan batch's review page and kept list (ticket ML-44 P2, D14).

    python -m coffeecv.negative_review BATCH      # BATCH/review.html, and BATCH/kept.txt if it has none

BATCH is a folder scripts/find_false_positives.py wrote (coffeecv.scan_batch): results.csv, and each candidate's photo
and overlay in review/. Its candidates are put in near-duplicate groups: shots of one camera chained while each is
within 3 s of the last (seg_dataset.GROUP_SECONDS, ADR 0029; the time from EXIF or the original's own file name,
results.csv's, never its review/ copy's folder__file nor the modification time, which a copy or a transfer sets alike
for a whole folder), and photos whose coffeecv.find_duplicates similarity reaches --similar (NEAR_DUPLICATE). The page
shows each group's overlays with the kind, the mask's area and the kept list's word; the kept list starts with one photo
kept per group, and the owner edits kept.txt (D14): keeps more, drops any with beans (D7), then reruns this to see the
edits on the page. A rebuild never changes a list the owner has: a candidate the scan found since is appended to it.
The intake reads the list (coffeecv.scan_batch.kept_photos; `negative_intake names --kept BATCH`).
"""
from __future__ import annotations

import argparse
import csv
import html
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from coffeecv import find_duplicates as fd
from coffeecv import negative_intake as ni
from coffeecv import scan_batch as sb
from coffeecv.seg_dataset import GROUP_SECONDS

# The find_duplicates similarity at which two candidates are one group (D14's near-duplicates), below its 0.97 for a
# copy. Basis: two hand-held shots of one grinder 12 s apart, another framing of one scene, scored 0.71
# (find_duplicates' docstring) and stay apart; the bursts 1-2 s apart in 15 neighbouring photos of the first batch
# scored 0.93-0.995 (the plan's P2 entry) and join. 0.85 is between the two, and find_duplicates' own bar for a pair
# worth a look by eye. Not in those sets: a fixed camera's frames of a changing scene, or one plain surface shot
# twice, which may reach 0.85 though the owner would keep both. The override is the owner's: keep more of a group in
# kept.txt, or --similar.
NEAR_DUPLICATE = 0.85


@dataclass(frozen=True)
class Candidate:
    """One candidate of the batch: its name in review/ and its results row's kind, mask area and verdict."""
    name: str
    photo: str
    kind: str
    mask_area: float
    verdict: str
    probe: str


def candidates(batch: Path) -> list[Candidate]:
    """The batch's candidates: every results row but kind "none", in results order."""
    with open(Path(batch) / sb.RESULTS, newline="") as f:
        return [Candidate(sb.flat_name(r["photo"]), r["photo"], r["kind"], float(r["mask_area_any"]), r["verdict"],
                          r["probe"]) for r in csv.DictReader(f) if r["kind"] != "none"]


def _times(batch: Path, cands: list[Candidate]) -> dict[str, tuple[str, datetime] | None]:
    """Each candidate's (clock, time): EXIF DateTimeOriginal or a time in its original's own file name (results.csv's
    path, not review/'s folder__file), on the camera's clock (its EXIF Model). None from the modification time alone."""
    review = Path(batch) / sb.REVIEW
    tags = ni.exif_tags([review / c.name for c in cands])
    out = {}
    for c in cands:
        t = tags.get(review / c.name, {})
        when, source = ni.shot_time(review / c.name, t, Path(c.photo).name)
        out[c.name] = None if source == "mtime" else (str(t.get("Model") or ""), when)
    return out


def _signature(path: Path):
    """find_duplicates' signature, or None for a photo it cannot read (it then groups by time only)."""
    try:
        return fd.signature(path)
    except Exception:   # noqa: BLE001 -- one unreadable photo is grouped by its time alone
        return None


def group_candidates(batch: Path, similar: float = NEAR_DUPLICATE, jobs: int = 1) -> list[list[Candidate]]:
    """The batch's candidates in near-duplicate groups (the module's docstring), each in time order (untimed ones
    after, by name), the groups in the order of their first photo. `jobs` processes read the photos' signatures."""
    cands = candidates(batch)
    parent = {c.name: c.name for c in cands}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    times = _times(batch, cands)
    by_clock: dict[str, list[tuple[datetime, str]]] = {}
    for c in cands:
        if times[c.name] is not None:
            by_clock.setdefault(times[c.name][0], []).append((times[c.name][1], c.name))
    for shots in by_clock.values():
        shots.sort()
        for (t0, a), (t1, b) in zip(shots, shots[1:]):
            if (t1 - t0).total_seconds() <= GROUP_SECONDS:
                union(a, b)
    paths = [Path(batch) / sb.REVIEW / c.name for c in cands]
    if jobs > 1:
        # spawn: rawpy's LibRaw runs OpenMP, which can deadlock in a forked worker (as find_duplicates)
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            sigs = list(pool.map(_signature, paths, chunksize=8))
    else:
        sigs = [_signature(p) for p in paths]
    for i, j in fd.similar_pairs(sigs, similar):
        union(cands[i].name, cands[j].name)

    def order(c: Candidate) -> tuple:
        t = times[c.name]
        return (t is None, t[1] if t else datetime.min, c.name)

    members: dict[str, list[Candidate]] = {}
    for c in sorted(cands, key=order):
        members.setdefault(find(c.name), []).append(c)
    return list(members.values())


PAGE = "review.html"


def build(batch: Path, similar: float = NEAR_DUPLICATE, jobs: int = 1) -> list[list[Candidate]]:
    """The batch's review page, and its kept list: written in its first state if the batch has none, else left as
    the owner has it, with any candidate it does not list appended (a scan still running finds more)."""
    batch = Path(batch)
    if not ni.ignored_by_git(batch / PAGE):
        raise ValueError(f"{batch} is not gitignored: the candidates' names must never be published (R1)")
    groups = group_candidates(batch, similar, jobs)
    names = [[c.name for c in g] for g in groups]
    path = batch / sb.KEPT_LIST
    if not path.exists():
        path.write_text(sb.first_kept_list(names))
    else:
        listed = {name for name, _ in sb.read_kept_list(batch)}
        added = sb.group_lines(names, listed)
        if added:
            with path.open("a") as f:
                f.write(f"# added {datetime.now():%Y-%m-%d %H:%M}: candidates the scan found since\n"
                        + "\n".join(added) + "\n")
    kept = {name for name, keep in sb.read_kept_list(batch) if keep}
    (batch / PAGE).write_text(page(groups, kept, batch.name))
    return groups


def _figure(c: Candidate, kept: bool) -> str:
    src = f"{sb.REVIEW}/" + quote(c.name)
    name = html.escape(c.name)
    probe = f", probe {html.escape(c.probe)}" if c.probe else ""
    word = sb.KEEP if kept else sb.DROP
    return (f'<figure data-name="{name}" data-list="{word}" class="{word}">'
            f'<a href="{src}.overlay.jpg" target="_blank"><img src="{src}.overlay.jpg" loading="lazy" alt=""></a>'
            f'<figcaption><span class="word">{word}</span> '
            f'<b>{html.escape(c.kind)}</b>, mask {c.mask_area:.2%}<br>{html.escape(c.verdict)}{probe}<br>'
            f'<a href="{src}" target="_blank" class="name">{name}</a></figcaption></figure>')


def page(groups: list[list[Candidate]], kept: set[str], title: str) -> str:
    """The review page: each group a section of its photos' overlays (mask red, crop box yellow), each with its kind,
    mask area, verdict and the kept list's word for it. The page only shows the list: the owner edits kept.txt."""
    n = sum(map(len, groups))
    sections = "\n".join(
        f'<section><h2>group {i} &middot; {len(g)} photo{"s" if len(g) > 1 else ""}</h2>'
        + "".join(_figure(c, c.name in kept) for c in g) + "</section>" for i, g in enumerate(groups, 1))
    return PAGE_HTML.replace("__TITLE__", html.escape(title)).replace("__COUNTS__", (
        f"{n} candidates in {len(groups)} groups; {len(kept)} kept")).replace(
        "__KEPT_LIST__", sb.KEPT_LIST).replace("__SECTIONS__", sections)


PAGE_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>ML-44 review: __TITLE__</title><style>
body{font-family:sans-serif;margin:0;padding:12px;background:#222;color:#eee}
header{position:sticky;top:0;background:#222;padding:6px 0;border-bottom:1px solid #444;z-index:1}
section{border-bottom:1px solid #444;padding:6px 0}
h2{font-size:14px;color:#aaa;margin:4px 0}
figure{display:inline-block;vertical-align:top;margin:4px;padding:4px;width:330px;background:#333;border:3px solid #333}
figure.keep{border-color:#2e7d32}
.word{font-weight:bold;text-transform:uppercase}
figure.keep .word{color:#6c6}
figure.drop .word{color:#999}
figure img{max-width:320px;max-height:320px;display:block}
figcaption{font-size:12px;line-height:1.4;margin-top:4px}
.name{color:#9cf;word-break:break-all}
</style></head><body>
<header><b>ML-44 review: __TITLE__</b> &middot; __COUNTS__ &middot;
 <span style="font-size:12px;color:#aaa">Each photo shows its line in __KEPT_LIST__ beside this page. To change one,
 edit __KEPT_LIST__ (keep more of a group, drop a photo with coffee beans, D7), then rerun
 python -m coffeecv.negative_review on this folder to see it here. Red: the segmenter's mask at any pixel; yellow: the
 crop box.</span>
</header>
__SECTIONS__
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coffeecv.negative_review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=Path, help="a batch folder of scripts/find_false_positives.py")
    ap.add_argument("--similar", type=float, default=NEAR_DUPLICATE,
                    help=f"photos at or above this find_duplicates similarity are one group [{NEAR_DUPLICATE}; "
                         f"{fd.THRESHOLD} is a copy]")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes reading the photos [all CPUs]")
    args = ap.parse_args(argv)
    if not (args.batch / sb.RESULTS).is_file():
        ap.error(f"{args.batch} has no {sb.RESULTS}: not a scan batch")
    groups = build(args.batch, args.similar, args.jobs)
    kept = sb.kept_photos(args.batch)
    print(f"{sum(map(len, groups))} candidates in {len(groups)} groups, {len(kept)} kept; "
          f"page {args.batch / PAGE}, kept list {args.batch / sb.KEPT_LIST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
