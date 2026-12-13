"""The intake's names and part 2's front check (ticket ML-44 P3).

    python -m coffeecv.negative_intake names SRC... --dest dataset/ood_negatives/user_realworld [--map FILE]
    python -m coffeecv.negative_intake front-check SRC...

names: D20's name for each photo under SRC (an accepted format's extension), YYYYMMDD_HHMMSS_<camera>_ood_negative.<ext>
as user_realworld/'s names since 2026-11-10. The time is EXIF DateTimeOriginal's, else a date and time in the original's
name (IMG_20260505_110109_307.jpg), else the file's modification time, local; the camera is EXIF Model as those names
write it (Pixel_9_Pro, GM1910, OnePlus: each EXIF string its own, D10), `unknown` without one; a stem the folder or the
batch already holds, whatever its extension (a photo's id drops it), takes -2, -3 after the time. Nothing is renamed or
copied here: the map from each original to its new name is written to FILE, by default VERY_BIG_NEGATIVES/
intake_names.csv, and the intake (P7) reads it. The originals' names and folders carry dates, places and people's names
(R1), so the map is refused anywhere git would publish it, and never overwritten.

front-check: part 2's check (D3). Each photo canonicalizes as the front canonicalizes an upload -- the front's size and
pixel ceilings from webapp/serving.toml, then canonical.canonicalize_with with FRONT_SETTINGS -- or its reason is
printed in the front's words. Exit 1 if any does not. How the models answer on it is another ticket's (D3).

kept_photos(BATCH): the candidates the owner kept from a scan batch, read from the kept list coffeecv.negative_review
writes beside its review/ and the owner edits (P2, D14).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from coffeecv import canonical
from coffeecv.config import REPO_ROOT

SUFFIX = "_ood_negative"


@dataclass(frozen=True)
class Named:
    original: Path
    new: str
    time_source: str


def exif_tags(paths: list[Path]) -> dict[Path, dict]:
    """EXIF DateTimeOriginal and Model of each photo, by one exiftool run (the paths on its stdin, so a batch of
    thousands fits). A photo without them has an empty entry; an exiftool that read nothing is an error, never a
    batch named from modification times."""
    if not paths:
        return {}
    proc = subprocess.run(["exiftool", "-j", "-q", "-q", "-charset", "filename=utf8", "-EXIF:DateTimeOriginal",
                           "-EXIF:Model", "-@", "-"], input="\n".join(map(str, paths)) + "\n",
                          capture_output=True, text=True)
    if not proc.stdout.strip():
        raise RuntimeError(f"exiftool read none of {len(paths)} photos: {proc.stderr.strip()}")
    return {Path(r["SourceFile"]): r for r in json.loads(proc.stdout)}


def camera_token(model: str | None) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", model or "").strip("_")
    return token or "unknown"


# A date and a time of day in a file name, as phones and messengers write them: 20260505_110109, 20260505-110109,
# 2021-03-04-07-08-09, 2021-03-04 07.08.09, PXL_20261125_140057201 (trailing milliseconds ignored).
NAME_TIME = re.compile(r"(?<!\d)(\d{4})-?(\d{2})-?(\d{2})[-_ T.]?(\d{2})[-.:]?(\d{2})[-.:]?(\d{2})")


def time_in_name(name: str) -> datetime | None:
    for m in NAME_TIME.finditer(name):
        try:
            when = datetime(*map(int, m.groups()))
        except ValueError:
            continue
        if 1990 <= when.year <= 2100:
            return when
    return None


def _exif_time(value: object) -> datetime | None:
    try:
        return datetime.strptime(str(value)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def shot_time(path: Path, tags: dict) -> tuple[datetime, str]:
    if (when := _exif_time(tags.get("DateTimeOriginal"))) is not None:
        return when, "exif"
    if (when := time_in_name(path.name)) is not None:
        return when, "name"
    return datetime.fromtimestamp(path.stat().st_mtime).replace(microsecond=0), "mtime"


def name_photos(paths: list[Path], dest: Path) -> list[Named]:
    tags = exif_tags(paths)
    taken = {f.stem.lower() for f in Path(dest).iterdir()} if Path(dest).is_dir() else set()
    dated = sorted(((*shot_time(p, tags.get(p, {})), p) for p in paths), key=lambda r: (r[0], str(r[2])))
    out = {}
    for shot, source, p in dated:
        camera, n = camera_token(tags.get(p, {}).get("Model")), 1
        while True:
            stem = f"{shot:%Y%m%d_%H%M%S}{'' if n == 1 else f'-{n}'}_{camera}{SUFFIX}"
            if stem.lower() not in taken:
                break
            n += 1
        taken.add(stem.lower())
        out[p] = Named(p, stem + p.suffix, source)
    return [out[p] for p in paths]


# Where the map goes by default: beside the candidates, in the gitignored VERY_BIG_NEGATIVES/ (the plan's finding 4).
DEFAULT_MAP = REPO_ROOT / "VERY_BIG_NEGATIVES" / "intake_names.csv"
MAP_FIELDS = ["original", "new", "time_source"]


def ignored_by_git(path: Path) -> bool:
    """True if git would not publish `path`: outside this repo, or ignored in it."""
    path = Path(path).resolve()
    if not path.is_relative_to(REPO_ROOT):
        return True
    return subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "--no-index", str(path)]).returncode == 0


def write_map(named: list[Named], path: Path) -> None:
    """The map from each original to its new name, as a CSV at `path`. The originals' names and folders carry dates,
    places and people's names (R1): refused where git would publish it, and never overwritten."""
    path = Path(path)
    if not ignored_by_git(path):
        raise ValueError(f"{path} is not gitignored: the map names the originals and must never be published (R1)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, MAP_FIELDS)
        w.writeheader()
        w.writerows({"original": str(n.original), "new": n.new, "time_source": n.time_source} for n in named)


# A scan batch's kept list (P2, D14): beside the batch's review/, written by coffeecv.negative_review and edited by the
# owner. One line per candidate, KEEP or DROP and the candidate's name in review/; a line starting with # is a note.
KEPT_LIST = "kept.txt"
KEEP, DROP = "keep", "drop"


def kept_list(batch: Path) -> list[tuple[str, bool]]:
    """Every candidate BATCH/kept.txt lists, as (its name in review/, kept), in the list's order. A line that is
    neither a note, KEEP nor DROP, a name twice, or a name with no photo in review/ is an error, never a photo
    silently left out."""
    review, entries, seen = Path(batch) / "review", [], set()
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
    """The photos the owner kept from a scan batch (D14): kept_list's KEEP lines, as paths in BATCH/review/."""
    return [Path(batch) / "review" / name for name, keep in kept_list(batch) if keep]


def front_limits() -> tuple[int, int, int]:
    """The front's ceilings from webapp/serving.toml: the upload's bytes, and the pixels of a photo and of a RAW one."""
    from webapp import serving
    front = serving.load()["front"]
    return front["max_upload_mb"] * 2**20, front["max_pixels"], front["raw_max_pixels"]


def front_check(path: Path, max_pixels: int | None = None) -> str | None:
    """Part 2's check (D3): None if `path` canonicalizes as the front would canonicalize it -- its size and pixel
    ceilings, then canonical.canonicalize_with and FRONT_SETTINGS -- else the reason, in the front's words. How the
    models answer on it is not asked (D3)."""
    max_bytes, photo_pixels, raw_pixels = front_limits()
    if max_pixels is None:
        max_pixels = raw_pixels if path.suffix.lower() in canonical.RAW_EXTENSIONS else photo_pixels
    data = Path(path).read_bytes()
    if len(data) > max_bytes:
        return f"this photo is {len(data) / 2**20:.1f} MB; the limit is {max_bytes // 2**20} MB"
    try:
        canonical.canonicalize_with(data, path.name, canonical.FRONT_SETTINGS, max_pixels)
    except canonical.TooLarge:
        return f"this photo has too many pixels; the limit is {max_pixels} pixels"
    except canonical.Unreadable as exc:
        return f"could not read this as an image: {exc}"
    except Exception as exc:   # noqa: BLE001 -- any other failure is a reason to report, not a stop (the ticket's §4)
        return f"failed to canonicalize: {type(exc).__name__}: {exc}"
    return None


def files_under(args: list[str]) -> list[Path]:
    """Every file named, and every file under every folder named, sorted; hidden ones under a folder left out."""
    out = []
    for a in map(Path, args):
        if not a.is_dir():
            out.append(a)
            continue
        out += [p for p in a.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(a).parts)]
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coffeecv.negative_intake", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    names = sub.add_parser("names", help="D20's names for the photos under SRC, and the map to them")
    names.add_argument("src", nargs="+", help="photos, or folders of them")
    names.add_argument("--dest", type=Path, required=True, help="the folder they go into (its names are taken)")
    names.add_argument("--map", type=Path, default=DEFAULT_MAP, help=f"where the map goes (default {DEFAULT_MAP})")
    check = sub.add_parser("front-check", help="part 2's check: each photo canonicalizes with the front's settings")
    check.add_argument("src", nargs="+", help="photos, or folders of them")
    args = ap.parse_args(argv)

    files = files_under(args.src)
    photos = [p for p in files if canonical.is_photo(p)]
    for p in files:
        if not canonical.is_photo(p):
            print(f"skipped, not an accepted format's extension: {p}")
    if args.command == "names":
        named = name_photos(photos, args.dest)
        write_map(named, args.map)
        by = {s: sum(n.time_source == s for n in named) for s in ("exif", "name", "mtime")}
        print(f"{len(named)} names, time from EXIF {by['exif']}, the name {by['name']}, the modification time "
              f"{by['mtime']}; map: {args.map}")
        return 0
    failed = 0
    for p in photos:
        reason = front_check(p)
        failed += reason is not None
        print(f"{'ok    ' if reason is None else 'FAIL  '}{p}" + ("" if reason is None else f": {reason}"))
    print(f"{len(photos) - failed} of {len(photos)} canonicalize with the front's settings")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
