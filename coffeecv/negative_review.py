"""A scan batch's review page and kept list (ticket ML-44 P2, D14).

    python -m coffeecv.negative_review BATCH      # BATCH/review.html, and BATCH/kept.txt if it has none

BATCH is a folder scripts/find_false_positives.py wrote: results.csv, and each candidate's photo and overlay in
review/. Its candidates are put in near-duplicate groups: shots of one camera chained while each is within 3 s of the
last (seg_dataset.GROUP_SECONDS, ADR 0029; the time from EXIF or the original's name, never the modification time,
which a copy or a transfer sets alike for a whole folder), and photos whose coffeecv.find_duplicates similarity
reaches --similar. The page shows each group's overlays with the kind and the mask's area; the kept list starts with
one photo kept per group, and the owner edits it (D14): keeps more, drops any with beans (D7). The page's boxes save
an edited list too. A rebuild never changes a list the owner has: a candidate the scan found since is appended to it.
The intake reads the list with coffeecv.negative_intake.kept_photos.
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

import numpy as np

from coffeecv import find_duplicates as fd
from coffeecv import negative_intake as ni
from coffeecv.seg_dataset import GROUP_SECONDS


@dataclass(frozen=True)
class Candidate:
    """One candidate of the batch: its name in review/ and its results row's kind, mask area and verdict."""
    name: str
    photo: str
    kind: str
    mask_area: float
    verdict: str
    probe: str


def flat_name(rel: str) -> str:
    """A photo's name in review/, as scripts/find_false_positives.py's flat_name gives it."""
    return rel.replace("/", "__")


def candidates(batch: Path) -> list[Candidate]:
    """The batch's candidates: every results row but kind "none", in results order."""
    with open(Path(batch) / "results.csv", newline="") as f:
        return [Candidate(flat_name(r["photo"]), r["photo"], r["kind"], float(r["mask_area_any"]), r["verdict"],
                          r["probe"]) for r in csv.DictReader(f) if r["kind"] != "none"]


def _times(batch: Path, cands: list[Candidate]) -> dict[str, tuple[str, datetime] | None]:
    """Each candidate's (clock, time): EXIF DateTimeOriginal or a time in the original's name, on the camera's clock
    (its EXIF Model). None from the modification time alone."""
    review = Path(batch) / "review"
    tags = ni.exif_tags([review / c.name for c in cands])
    out = {}
    for c in cands:
        t = tags.get(review / c.name, {})
        when, source = ni.shot_time(review / c.name, t)
        out[c.name] = None if source == "mtime" else (str(t.get("Model") or ""), when)
    return out


def _signature(path: Path):
    """find_duplicates' signature, or None for a photo it cannot read (it then groups by time only)."""
    try:
        return fd.signature(path)
    except Exception:   # noqa: BLE001 -- one unreadable photo is grouped by its time alone
        return None


def similar_pairs(sigs: list, similar: float) -> list[tuple[int, int]]:
    """The pairs (i, j), i < j, whose find_duplicates.similarity reaches `similar`: best over the 8 rotations and
    mirrorings whose aspect ratio matches, as find_duplicates.similarity scores one pair, here for every pair at once.
    A None signature pairs with nothing."""
    idx = [i for i, s in enumerate(sigs) if s is not None]
    if len(idx) < 2:
        return []
    thumbs = np.stack([sigs[i][0].ravel() for i in idx])                     # (n, THUMB²)
    aspect = np.array([sigs[i][1][0] / sigs[i][1][1] for i in idx])          # width / height
    best = np.full((len(idx), len(idx)), -1.0)
    for k in range(4):
        fits = np.abs(np.outer(1 / aspect if k % 2 else aspect, 1 / aspect) - 1) <= fd.ASPECT_TOLERANCE
        for flip in (False, True):
            turned = np.stack([(np.rot90(sigs[i][0], k)[:, ::-1] if flip else np.rot90(sigs[i][0], k)).ravel()
                               for i in idx])
            best = np.where(fits, np.maximum(best, turned @ thumbs.T), best)
    a, b = np.nonzero(np.triu(best >= similar, 1) | np.tril(best >= similar, -1).T)
    return sorted({(idx[i], idx[j]) for i, j in zip(a, b)})


def group_candidates(batch: Path, similar: float = fd.THRESHOLD, jobs: int = 1) -> list[list[Candidate]]:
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
    paths = [Path(batch) / "review" / c.name for c in cands]
    if jobs > 1:
        # spawn: rawpy's LibRaw runs OpenMP, which can deadlock in a forked worker (as find_duplicates)
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            sigs = list(pool.map(_signature, paths, chunksize=8))
    else:
        sigs = [_signature(p) for p in paths]
    for i, j in similar_pairs(sigs, similar):
        union(cands[i].name, cands[j].name)

    def order(c: Candidate) -> tuple:
        t = times[c.name]
        return (t is None, t[1] if t else datetime.min, c.name)

    members: dict[str, list[Candidate]] = {}
    for c in sorted(cands, key=order):
        members.setdefault(find(c.name), []).append(c)
    return list(members.values())


PAGE = "review.html"


def _group_lines(groups: list[list[Candidate]], listed: set[str] = frozenset()) -> list[str]:
    """A note per group, then a line per photo not in `listed`: the group's first kept unless one of its photos is
    listed already (the owner has decided on that group), the rest dropped (D14)."""
    lines = []
    for i, g in enumerate(groups, 1):
        new = [c for c in g if c.name not in listed]
        if not new:
            continue
        lines.append(f"# group {i}: {len(g)} photo{'s' if len(g) > 1 else ''}"
                     + (f", {len(g) - len(new)} listed above" if len(new) < len(g) else ""))
        first = len(new) == len(g)
        lines += [f"{ni.KEEP if first and j == 0 else ni.DROP}  {c.name}" for j, c in enumerate(new)]
    return lines


def kept_list(groups: list[list[Candidate]]) -> str:
    """The kept list's first state: the first photo of each group kept, the rest dropped (D14)."""
    return "\n".join([
        f"# The kept list of this scan batch (ticket ML-44 D14): one line per candidate, '{ni.KEEP}' or '{ni.DROP}' "
        "then its name in review/.",
        f"# One photo of each group starts kept. Write '{ni.KEEP}' to keep more of a group, '{ni.DROP}' to drop a "
        "photo with coffee beans (D7); see review.html.",
        "# A line starting with # is a note. The intake reads this file (coffeecv.negative_intake.kept_photos).",
        *_group_lines(groups)]) + "\n"


def build(batch: Path, similar: float = fd.THRESHOLD, jobs: int = 1) -> list[list[Candidate]]:
    """The batch's review page, and its kept list: written in its first state if the batch has none, else left as
    the owner has it, with any candidate it does not list appended (a scan still running finds more)."""
    batch = Path(batch)
    if not ni.ignored_by_git(batch / PAGE):
        raise ValueError(f"{batch} is not gitignored: the candidates' names must never be published (R1)")
    groups = group_candidates(batch, similar, jobs)
    path = batch / ni.KEPT_LIST
    if not path.exists():
        path.write_text(kept_list(groups))
    else:
        listed = {name for name, _ in ni.kept_list(batch)}
        added = _group_lines(groups, listed)
        if added:
            with path.open("a") as f:
                f.write(f"# added {datetime.now():%Y-%m-%d %H:%M}: candidates the scan found since\n"
                        + "\n".join(added) + "\n")
    kept = {name for name, keep in ni.kept_list(batch) if keep}
    (batch / PAGE).write_text(page(groups, kept, batch.name))
    return groups


def _figure(c: Candidate, kept: bool) -> str:
    src = "review/" + quote(c.name)
    name = html.escape(c.name)
    probe = f", probe {html.escape(c.probe)}" if c.probe else ""
    return (f'<figure data-name="{name}" class="{"kept" if kept else ""}">'
            f'<a href="{src}.overlay.jpg" target="_blank"><img src="{src}.overlay.jpg" loading="lazy" alt=""></a>'
            f'<figcaption><label><input type="checkbox" data-name="{name}"{" checked" if kept else ""}> keep</label> '
            f'<b>{html.escape(c.kind)}</b>, mask {c.mask_area:.2%}<br>{html.escape(c.verdict)}{probe}<br>'
            f'<a href="{src}" target="_blank" class="name">{name}</a></figcaption></figure>')


def page(groups: list[list[Candidate]], kept: set[str], title: str) -> str:
    """The review page: each group a section of its photos' overlays (mask red, crop box yellow), each with its kind,
    mask area, verdict and a keep box as the kept list has it; a button saves the boxes as a new kept list."""
    n = sum(map(len, groups))
    sections = "\n".join(
        f'<section><h2>group {i} &middot; {len(g)} photo{"s" if len(g) > 1 else ""}</h2>'
        + "".join(_figure(c, c.name in kept) for c in g) + "</section>" for i, g in enumerate(groups, 1))
    return PAGE_HTML.replace("__TITLE__", html.escape(title)).replace("__COUNTS__", (
        f"{n} candidates in {len(groups)} groups; <span id=\"kept\">{len(kept)}</span> kept")).replace(
        "__HEADER__", html.escape(kept_list([]))).replace("__SECTIONS__", sections)


PAGE_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>ML-44 review: __TITLE__</title><style>
body{font-family:sans-serif;margin:0;padding:12px;background:#222;color:#eee}
header{position:sticky;top:0;background:#222;padding:6px 0;border-bottom:1px solid #444;z-index:1}
section{border-bottom:1px solid #444;padding:6px 0}
h2{font-size:14px;color:#aaa;margin:4px 0}
figure{display:inline-block;vertical-align:top;margin:4px;padding:4px;width:330px;background:#333;border:3px solid #333}
figure.kept{border-color:#2e7d32}
figure img{max-width:320px;max-height:320px;display:block}
figcaption{font-size:12px;line-height:1.4;margin-top:4px}
.name{color:#9cf;word-break:break-all}
button{font-size:15px;padding:6px 10px}
</style></head><body>
<header><b>ML-44 review: __TITLE__</b> &middot; __COUNTS__ &middot;
 <button onclick="save()">Save the kept list</button>
 <span style="font-size:12px;color:#aaa">Tick to keep, untick a photo with coffee beans (D7). The saved
 kept.txt replaces the one beside this page. Red: the segmenter's mask at any pixel; yellow: the crop box.</span>
</header>
<pre id="head" hidden>__HEADER__</pre>
__SECTIONS__
<script>
const boxes = [...document.querySelectorAll('input[type=checkbox]')];
function count() {
  document.getElementById('kept').textContent = boxes.filter(b => b.checked).length;
}
boxes.forEach(b => b.addEventListener('change', () => {
  b.closest('figure').classList.toggle('kept', b.checked); count();
}));
function save() {
  let text = document.getElementById('head').textContent;
  document.querySelectorAll('section').forEach((s, i) => {
    const bs = [...s.querySelectorAll('input[type=checkbox]')];
    text += `# group ${i + 1}: ${bs.length} photo${bs.length > 1 ? 's' : ''}\\n`;
    bs.forEach(b => text += `${b.checked ? 'keep' : 'drop'}  ${b.dataset.name}\\n`);
  });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: 'text/plain'}));
  a.download = 'kept.txt';
  a.click();
}
</script></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coffeecv.negative_review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=Path, help="a batch folder of scripts/find_false_positives.py")
    ap.add_argument("--similar", type=float, default=fd.THRESHOLD,
                    help=f"photos at or above this find_duplicates similarity are one group [{fd.THRESHOLD}: a copy]")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes reading the photos [all CPUs]")
    args = ap.parse_args(argv)
    if not (args.batch / "results.csv").is_file():
        ap.error(f"{args.batch} has no results.csv: not a scan batch")
    groups = build(args.batch, args.similar, args.jobs)
    kept = ni.kept_photos(args.batch)
    print(f"{sum(map(len, groups))} candidates in {len(groups)} groups, {len(kept)} kept; "
          f"page {args.batch / PAGE}, kept list {args.batch / ni.KEPT_LIST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
