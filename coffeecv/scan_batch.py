"""A false-positive scan batch's folder, and its kept list's format (ticket ML-44 P1, P2, D14): the one definition the
scan (scripts/find_false_positives.py), the review page (coffeecv.negative_review) and the intake
(coffeecv.negative_intake) share. Stdlib only, so the scan imports it without the rest.

BATCH holds RESULTS (a row per photo answered, its path under the photos folder in "photo") and REVIEW/, each
candidate's photo under its flat_name and its overlay beside it. KEPT_LIST, beside REVIEW/, is written by
coffeecv.negative_review and edited by the owner: one line per candidate, KEEP or DROP and its name in REVIEW/; a line
starting with # is a note.
"""
from __future__ import annotations

import csv
from pathlib import Path

REVIEW = "review"
RESULTS = "results.csv"
KEPT_LIST = "kept.txt"
KEEP, DROP = "keep", "drop"


def flat_name(rel: str) -> str:
    """A photo's name in REVIEW/: its path under the photos folder, "/" as "__", so two folders' photos of one name
    stay apart. Not reversible (a folder's own name may hold "__"): RESULTS's "photo" is the original's path."""
    return rel.replace("/", "__")


def originals(batch: Path) -> dict[str, str]:
    """Each answered photo's name in REVIEW/ (flat_name) to its path under the photos folder, from RESULTS."""
    with open(Path(batch) / RESULTS, newline="") as f:
        return {flat_name(r["photo"]): r["photo"] for r in csv.DictReader(f)}


def first_kept_list(groups: list[list[str]]) -> str:
    """KEPT_LIST's first state, for candidates (names in REVIEW/) in near-duplicate groups: the first photo of each
    group kept, the rest dropped (D14)."""
    return "\n".join([
        f"# The kept list of this scan batch (ticket ML-44 D14): one line per candidate, '{KEEP}' or '{DROP}' then its "
        f"name in {REVIEW}/.",
        f"# One photo of each group starts kept. Edit this file: '{KEEP}' to keep more of a group, '{DROP}' to drop a "
        "photo with coffee beans (D7); review.html shows the groups, and a rebuild of it shows the edits.",
        "# A line starting with # is a note. The intake reads this file (coffeecv.scan_batch.kept_photos).",
        *group_lines(groups)]) + "\n"


def group_lines(groups: list[list[str]], listed: set[str] = frozenset()) -> list[str]:
    """A note per group, then a line per photo not in `listed`: the group's first kept unless one of its photos is
    listed already (the owner has decided on that group), the rest dropped (D14)."""
    lines = []
    for i, g in enumerate(groups, 1):
        new = [n for n in g if n not in listed]
        if not new:
            continue
        lines.append(f"# group {i}: {len(g)} photo{'s' if len(g) > 1 else ''}"
                     + (f", {len(g) - len(new)} listed above" if len(new) < len(g) else ""))
        first = len(new) == len(g)
        lines += [f"{KEEP if first and j == 0 else DROP}  {n}" for j, n in enumerate(new)]
    return lines


def read_kept_list(batch: Path) -> list[tuple[str, bool]]:
    """Every candidate BATCH/KEPT_LIST lists, as (its name in REVIEW/, kept), in the list's order. A line that is
    neither a note, KEEP nor DROP, a name twice, or a name with no photo in REVIEW/ is an error, never a photo
    silently left out."""
    review, entries, seen = Path(batch) / REVIEW, [], set()
    for n, line in enumerate((Path(batch) / KEPT_LIST).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        word, _, name = line.strip().partition(" ")
        name = name.strip()
        where = f"{Path(batch) / KEPT_LIST}, line {n}"
        if word not in (KEEP, DROP) or not name:
            raise ValueError(f"{where}: {line!r} is not '{KEEP} NAME' or '{DROP} NAME'")
        if name in seen:
            raise ValueError(f"{where}: {name} is listed twice")
        if not (review / name).is_file():
            raise ValueError(f"{where}: no {name} in {review}")
        seen.add(name)
        entries.append((name, word == KEEP))
    return entries


def kept_photos(batch: Path) -> list[Path]:
    """The photos the owner kept from a scan batch (D14): read_kept_list's KEEP lines, as paths in BATCH/REVIEW/."""
    return [Path(batch) / REVIEW / name for name, keep in read_kept_list(batch) if keep]
