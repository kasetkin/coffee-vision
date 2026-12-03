"""One JPEG XL's model picture on a host, described by tile hashes; two hosts' descriptions compared here (OPS-27).

ML-37 D22: the front's model picture of a photo is the host's, to at most 1 level (ticket OPS-27 D7). Sent to each
host at check time and run there by the release's own interpreter with the release's root on PYTHONPATH, so the
read-back (coffeecv.canonical.load_canonical) is the release's (D6). Standard library, numpy and the release's coffeecv
only: the front's venv has nothing more.

On a host, round one, then round two only for the tiles whose hashes differ (D5):

    PYTHONPATH=RELEASE RELEASE/.venv/bin/python -B model_picture.py describe PHOTO.jxl [--tile N]
    PYTHONPATH=RELEASE RELEASE/.venv/bin/python -B model_picture.py tiles PHOTO.jxl IDS_FILE [--tile N]   # - = stdin

describe prints one line, `PICTURE <json>`: the picture's height, width, channels, sha256, the tile side and one 8-byte
BLAKE2b per tile (base64, row-major over the tile grid, the edge tiles cut short), and this process's peak memory
(ru_maxrss, D10). A release without load_canonical (one before ML-37, which a rollback can reach) prints
`PICTURE {"skip": ...}` and exits 0; any other error exits non-zero (D9). tiles prints one line, `TILES <json>`: the
picture's size and sha256, the ids, and the named tiles' raw bytes (zlib, base64), for the second round.

Here, on the two hosts' outputs:

    python model_picture.py differing FRONT.picture HOST.picture > IDS     # the ids to fetch; empty: none
    python model_picture.py compare FRONT.picture HOST.picture [--tiles FRONT.tiles HOST.tiles] [--labels front host]

compare prints the hashes, the peaks, the largest difference and the number of differing samples, and exits 1 over
the bar, on a different size or when the check cannot run (one side skipped, the tiles missing or of another picture);
both sides skipped is a note and exit 0. differing exits 1 when the two cannot be compared tile by tile, or when
more than MAX_TILES tiles differ, which compare fails unfetched.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import resource
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TILE = 16       # a tile's side in pixels (D5); the edge tiles are cut short
DIGEST = 8      # bytes of BLAKE2b per tile: 0.4 MB of hashes for a 12 MP picture's 47,000 tiles
BAR = 1         # the largest accepted difference, in 8-bit levels (D7)
# The most differing tiles round two fetches (OPS-27 P2, an implementation choice for the owner to confirm): 2,000 tiles
# of 16 px are 1.5 MB of samples per host, about 5 s over a 0.3 MB/s link (OPS-29), where every tile of a 12 MP
# picture would be 48 MB. P8's by-hand check found 431 differing pixels, so at most 431 tiles; a difference over
# 2,000 tiles is no 1-level rounding to pass unseen, and it fails (D7, D9) with its count, unfetched.
MAX_TILES = 2000


# ----- on a host -----

def _sha256(picture: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(picture).tobytes()).hexdigest()


def _header(picture: np.ndarray, tile: int) -> dict:
    h, w, c = picture.shape
    return {"height": h, "width": w, "channels": c, "tile": tile, "sha256": _sha256(picture)}


def describe(picture: np.ndarray, tile: int = TILE) -> dict:
    """A model picture (H x W x 3 uint8) as its size, sha256 and one hash per tile, row-major over the tile grid,
    joined in `tiles`."""
    h, w = picture.shape[:2]
    tiles = b"".join(hashlib.blake2b(np.ascontiguousarray(picture[y:y + tile, x:x + tile]).tobytes(),
                                     digest_size=DIGEST).digest()
                     for y in range(0, h, tile) for x in range(0, w, tile))
    return {**_header(picture, tile), "tiles": tiles}


def _tile_box(desc: dict, i: int) -> tuple[slice, slice]:
    tile, columns = desc["tile"], -(-desc["width"] // desc["tile"])
    y, x = divmod(i, columns)
    return slice(y * tile, min((y + 1) * tile, desc["height"])), slice(x * tile, min((x + 1) * tile, desc["width"]))


def tiles(picture: np.ndarray, ids: list[int], tile: int = TILE) -> dict:
    """The raw bytes of the tiles `ids` of a model picture, for the second round (D5), with the picture's size and
    sha256: each tile H x W x 3 uint8 row by row, the tiles in the order of `ids`, joined in `data`."""
    header = _header(picture, tile)
    data = b"".join(np.ascontiguousarray(picture[_tile_box(header, i)]).tobytes() for i in ids)
    return {**header, "ids": list(ids), "data": data}


# ----- the output format -----

def line(kind: str, payload: dict) -> str:
    """`KIND <json>`, the bytes fields (tiles, data) as base64, the tile data zlib-compressed first."""
    out = dict(payload)
    if "tiles" in out:
        out["tiles"] = base64.b64encode(out["tiles"]).decode("ascii")
    if "data" in out:
        out["data"] = base64.b64encode(zlib.compress(out["data"])).decode("ascii")
    return f"{kind} {json.dumps(out, sort_keys=True)}"


def read_line(text: str, kind: str) -> dict:
    """The one `KIND <json>` line of a host's output, as describe or tiles made it."""
    found = [ln[len(kind) + 1:] for ln in text.splitlines() if ln.startswith(kind + " ")]
    if len(found) != 1:
        raise ValueError(f"expected exactly one {kind} line, found {len(found)}")
    out = json.loads(found[0])
    if "tiles" in out:
        out["tiles"] = base64.b64decode(out["tiles"])
    if "data" in out:
        out["data"] = zlib.decompress(base64.b64decode(out["data"]))
    return out


# ----- the comparison, here -----

class Mismatch(Exception):
    """Two descriptions that cannot be compared tile by tile: a different size or tile grid, a failure (D7)."""


def _size(desc: dict) -> str:
    return f"{desc['width']} x {desc['height']} x {desc['channels']}"


def differing_tiles(a: dict, b: dict) -> list[int]:
    """The ids of the tiles whose hashes differ; none when the whole pictures' hashes are equal. Mismatch when the
    sizes or the tile grids differ, or more than MAX_TILES tiles differ."""
    if _size(a) != _size(b):
        raise Mismatch(f"the model pictures are {_size(a)} and {_size(b)}")
    if a["tile"] != b["tile"] or len(a["tiles"]) != len(b["tiles"]):
        raise Mismatch(f"the tile grids differ: {a['tile']} px and {b['tile']} px")
    if a["sha256"] == b["sha256"]:
        return []
    ha, hb = (np.frombuffer(d["tiles"], np.dtype((np.void, DIGEST))) for d in (a, b))
    ids = np.flatnonzero(ha != hb).tolist()
    if len(ids) > MAX_TILES:
        raise Mismatch(f"too many differing tiles: {len(ids)}, over the {MAX_TILES} fetched at most (MAX_TILES)")
    return ids


@dataclass
class Result:
    largest: int = 0                  # the largest absolute difference over every pixel and channel, in levels
    samples: int = 0                  # how many samples (pixel x channel) differ
    tiles: int = 0                    # how many tiles differ
    failures: list[str] = field(default_factory=list)
    skipped: str | None = None        # both releases without the read-back (D6): why


def _tile_arrays(t: dict, ids: list[int]) -> dict[int, np.ndarray]:
    out, at = {}, 0
    for i in t["ids"]:
        ys, xs = _tile_box(t, i)
        shape = (ys.stop - ys.start, xs.stop - xs.start, t["channels"])
        n = shape[0] * shape[1] * shape[2]
        out[i] = np.frombuffer(t["data"][at:at + n], np.uint8).reshape(shape)
        at += n
    if at != len(t["data"]):
        raise Mismatch(f"the tiles hold {len(t['data'])} bytes, their ids {at}")
    missing = sorted(set(ids) - set(out))
    if missing:
        raise Mismatch(f"{len(missing)} differing tiles not fetched, the first {missing[0]}")
    return out


def compare(a: dict, b: dict, a_tiles: dict | None = None, b_tiles: dict | None = None,
            labels: tuple[str, str] = ("front", "host")) -> Result:
    """Two hosts' descriptions of one JPEG XL's model picture, and, when the hashes differ, the differing tiles from
    each: the largest absolute difference and the number of differing samples; over D7's bar, a different size or a
    check that cannot run, a failure (D9). Both without the read-back, a skip (D6)."""
    skips = [f"{label}'s release: {d['skip']}" for label, d in zip(labels, (a, b)) if "skip" in d]
    if len(skips) == 2:
        return Result(skipped="; ".join(skips))
    if skips:
        return Result(failures=[f"the check cannot run on the {skips[0]}"])
    try:
        ids = differing_tiles(a, b)
        if not ids:
            return Result()
        for label, desc, t in zip(labels, (a, b), (a_tiles, b_tiles)):
            if t is None:
                raise Mismatch(f"the hashes differ in {len(ids)} tiles and the {label}'s tiles were not fetched")
            if t["sha256"] != desc["sha256"] or t["tile"] != desc["tile"]:
                raise Mismatch(f"the {label}'s tiles come from another picture ({t['sha256'][:16]}, described "
                               f"{desc['sha256'][:16]})")
        ta, tb = _tile_arrays(a_tiles, ids), _tile_arrays(b_tiles, ids)
    except Mismatch as exc:
        return Result(failures=[str(exc)])
    result = Result(tiles=len(ids))
    for i in ids:
        d = np.abs(ta[i].astype(np.int16) - tb[i].astype(np.int16))
        result.largest = max(result.largest, int(d.max()))
        result.samples += int(np.count_nonzero(d))
    if result.largest > BAR:
        result.failures.append(f"the model pictures differ by up to {result.largest} levels (bar: {BAR})")
    return result


# ----- the command line -----

def _peak_mb() -> int:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)   # KiB on Linux


def _read_back(photo: Path) -> np.ndarray | str:
    """The release's model picture of `photo`, or why this release has none (D6)."""
    sys.dont_write_bytecode = True   # a release is immutable: no __pycache__ in it
    # ML-37's read-back is coffeecv/readback.py (load_canonical is older, ML-19): a release without the module, or
    # without coffeecv, predates it, and its canonical is not imported. Found but failing to import is a failure (D9).
    try:
        found = importlib.util.find_spec("coffeecv.readback") is not None
    except ModuleNotFoundError:   # no coffeecv at all
        found = False
    if not found:
        return "no coffeecv.readback (a release from before ML-37)"
    from coffeecv import canonical
    return canonical.load_canonical(photo.read_bytes())


def _read_ids(source: str) -> list[int]:
    text = sys.stdin.read() if source == "-" else Path(source).read_text()
    return [int(t) for t in text.split()]


def _cli_compare(args) -> int:
    a, b = (read_line(p.read_text(), "PICTURE") for p in (args.a, args.b))
    at, bt = (read_line(p.read_text(), "TILES") for p in args.tiles) if args.tiles else (None, None)
    labels = tuple(args.labels)
    result = compare(a, b, at, bt, labels)
    if result.skipped:
        print(f"  model picture  skipped: {result.skipped}")
        return 0
    for label, d in zip(labels, (a, b)):
        if "skip" not in d:
            print(f"  model picture  {label:6} {_size(d)}, sha256 {d['sha256']}, peak {d['peak_mb']} MB")
    if not result.failures or result.tiles:
        print(f"  model picture  largest difference {result.largest}, {result.samples} samples differ in "
              f"{result.tiles} of {len(a['tiles']) // DIGEST} tiles (8-bit levels, bar {BAR})")
    for f in result.failures:
        print(f"  FAIL: model picture: {f}")
    return 1 if result.failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("describe", help="on a host: the picture's size, sha256, tile hashes and peak memory")
    p.add_argument("photo", type=Path)
    p.add_argument("--tile", type=int, default=TILE)
    p = sub.add_parser("tiles", help="on a host: the raw bytes of the tiles named in IDS (a file, - = stdin)")
    p.add_argument("photo", type=Path)
    p.add_argument("ids")
    p.add_argument("--tile", type=int, default=TILE)
    p = sub.add_parser("differing", help="here: the ids of the tiles whose hashes differ, one per line")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p = sub.add_parser("compare", help="here: the largest difference against the bar")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--tiles", type=Path, nargs=2, metavar=("A_TILES", "B_TILES"))
    p.add_argument("--labels", nargs=2, default=["front", "host"])
    args = ap.parse_args()

    if args.cmd in ("describe", "tiles"):
        picture = _read_back(args.photo)
        if isinstance(picture, str):
            print(line("PICTURE" if args.cmd == "describe" else "TILES", {"skip": picture}))
            return 0
        payload = describe(picture, args.tile) if args.cmd == "describe" else tiles(picture, _read_ids(args.ids),
                                                                                       args.tile)
        print(line("PICTURE" if args.cmd == "describe" else "TILES", {**payload, "peak_mb": _peak_mb()}))
        return 0
    if args.cmd == "differing":
        a, b = (read_line(p.read_text(), "PICTURE") for p in (args.a, args.b))
        if "skip" in a or "skip" in b:
            return 0   # compare decides: both skipped, a note; one, a failure
        try:
            ids = differing_tiles(a, b)
        except Mismatch as exc:
            print(f"model_picture: {exc}", file=sys.stderr)
            return 1
        print("\n".join(map(str, ids)) if ids else "", end="\n" if ids else "")
        return 0
    return _cli_compare(args)


if __name__ == "__main__":
    sys.exit(main())
