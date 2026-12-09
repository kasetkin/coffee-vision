"""Inventory of the DVC cache and the remote: what is kept, and every other object by category (OPS-37 D1, D5, D15).

    python -m coffeecv.dvc_inventory --out DIR [--repo PATH] [--remote-listing FILE] [--list A,B,...]

Read-only. It parses every dvc.lock and .dvc file of every commit (all refs) and of the working tree, expands
each .dir from the local cache, and ties each object to the output paths that name it. Kept (D1) is every object
named, as an output or a stage dependency, at the tip of a local branch or in the working tree; every other object
of either store is a candidate, in the category of the paths that name it (`CATEGORIES`, a path rule each), or O
when no commit names it. The stores are read from their files, never from DVC's status (R3): the local cache by
walking `.dvc/cache/files/md5`, the remote by one `find` over SSH (or a listing file given with --remote-listing).

It writes into --out only: `inventory.txt` (the table, the commits it could not read, the kept objects absent from a
store) and, with --list, `list-local.txt` and `list-remote.txt`, the named categories' objects each store holds, one
`files/md5/xx/yyyy` path per line, for the deletions of OPS-37 P4 and P5. A list is refused while a commit could not
be read or a kept .dir is on the remote but not in the local cache: the kept set would then be incomplete (R2, R4).
A kept .dir in neither store is reported and does not block: nothing can expand it. On 2026-12-09 there were five,
all stage dependencies' listings DVC never stored (old data/canonical, dataset/ood_negatives, third_party/...).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import shlex
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml

GIB = 2 ** 30
ORPHAN = "O"


@dataclass(frozen=True)
class Category:
    """A path rule: an output path starting with one of `prefixes` (and, when `at_tip` is set, named or not at a
    kept tip) is in this category. An object named by paths of several categories goes to the first in
    `CATEGORIES`."""
    id: str
    title: str
    prefixes: tuple[str, ...]
    at_tip: bool | None = None


# The ticket's categories (OPS-37 section 2), in precedence order. G takes every path the others do not.
CATEGORIES = (
    Category("A", "Superseded crops, data/segcropped/*", ("data/segcropped/",)),
    Category("B", "Superseded canonical photos, data/canonical/*", ("data/canonical/",)),
    Category("C", "The ResNet trainer's outputs, outputs/", ("outputs/",)),
    Category("D2", "Removed dataset folders", ("dataset/",), at_tip=False),
    Category("D1", "Pre-strip originals of today's dataset/ sessions", ("dataset/",), at_tip=True),
    Category("E", "Superseded ML-7 GPU artifacts, analysis/", ("analysis/",)),
    Category("F", "Retired model checkpoints, models/", ("models/",)),
    Category("G", "Small retired outputs (everything else)", ("",)),
)
ORPHAN_TITLE = "Orphans: objects no commit names"


@dataclass
class Inventory:
    kept: set[str]                       # objects named at a kept tip or in the working tree
    category: dict[str, str]             # every other object of a store or a commit -> category id
    local: dict[str, int]                # object -> size, the local cache's files
    remote: dict[str, int]               # object -> size, the remote's files
    tips: dict[str, str]                 # kept branch -> commit
    unreadable: list[tuple[str, str]]    # (commit or "working tree", file) DVC files that did not parse
    unexpanded: set[str] = field(default_factory=set)       # .dir objects named somewhere but absent locally
    kept_unexpanded: set[str] = field(default_factory=set)  # those of them that are kept
    stored: set[str] = field(default_factory=set)  # kept objects DVC stores: outputs at a kept tip, not git-tracked


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def object_key(rel: str) -> str | None:
    """`xx/yyyy` or `files/md5/xx/yyyy` -> `xxyyyy`; None for anything else."""
    rel = rel.removeprefix("files/md5/")
    head, _, tail = rel.partition("/")
    return head + tail if len(head) == 2 and tail and "/" not in tail else None


def read_listing(lines) -> dict[str, int]:
    """A store's listing, `<path> <size>` per line, path relative to the store or to its files/md5."""
    sizes = {}
    for line in lines:
        path, _, size = line.rstrip("\n").rpartition(" ")
        if (key := object_key(path)) and size.isdigit():
            sizes[key] = int(size)
    return sizes


def list_cache(cache: Path) -> dict[str, int]:
    """The local cache's objects, from its files."""
    sizes = {}
    if not cache.is_dir():
        return sizes
    for sub in os.scandir(cache):
        if sub.is_dir(follow_symlinks=False) and len(sub.name) == 2:
            for entry in os.scandir(sub.path):
                if entry.is_file(follow_symlinks=False):
                    sizes[sub.name + entry.name] = entry.stat(follow_symlinks=False).st_size
    return sizes


def parse_dvc_file(name: str, text: str) -> list[tuple[str, str, str]] | None:
    """The (path, md5, "outs" or "deps") a dvc.lock or .dvc file names; None if it does not parse."""
    try:
        doc = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return None
    if not isinstance(doc, dict):
        return None
    base = posixpath.dirname(name)
    if posixpath.basename(name) == "dvc.lock":
        stages = doc.get("stages")
        if "stages" not in doc and doc:
            return None          # a lock DVC would not read this way (DVC 1's schema): report it, never guess
        entries = [(kind, e) for st in (stages or {}).values() for kind in ("outs", "deps")
                   for e in (st or {}).get(kind) or []]
    else:
        entries = [(kind, e) for kind in ("outs", "deps") for e in doc.get(kind) or []]
    try:
        return [(posixpath.normpath(posixpath.join(base, e["path"])), e["md5"], kind)
                for kind, e in entries if e.get("md5")]
    except (TypeError, KeyError, AttributeError):
        return None


def _is_dvc_file(name: str) -> bool:
    return name.endswith(".dvc") or posixpath.basename(name) == "dvc.lock"


def _path_category(path: str, tip_paths: set[str]) -> str:
    for cat in CATEGORIES:
        if path.startswith(cat.prefixes) and (cat.at_tip is None or cat.at_tip == (path in tip_paths)):
            return cat.id
    raise AssertionError(f"no category for {path}")   # G's empty prefix takes every path


def take_inventory(repo: Path, remote: dict[str, int]) -> Inventory:
    repo = Path(repo)
    cache = repo / ".dvc/cache/files/md5"
    local = list_cache(cache)
    # A file's paths are relative to its directory, so one blob in two directories names two sets of paths.
    blobs: dict[tuple[str, str], list[tuple[str, str, str]] | None] = {}
    unreadable: list[tuple[str, str]] = []
    tips = dict(line.split() for line in
                _git(repo, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads").splitlines())
    per_commit: dict[str, set[tuple[str, str, str]]] = {}
    tracked: set[str] = set()        # every file a kept tip tracks
    for commit in _git(repo, "rev-list", "--all").split():
        pairs = per_commit[commit] = set()
        for line in _git(repo, "ls-tree", "-r", "-z", commit).split("\0"):
            if not line:
                continue
            meta, name = line.split("\t", 1)
            if commit in tips.values():
                tracked.add(name)
            if not _is_dvc_file(name):
                continue
            key = (meta.split()[2], name if posixpath.basename(name) == "dvc.lock" else posixpath.dirname(name))
            if key not in blobs:
                blobs[key] = parse_dvc_file(name, _git(repo, "cat-file", "blob", key[0]))
            if blobs[key] is None:
                unreadable.append((commit, name))
            else:
                pairs |= set(blobs[key])
    keep_pairs = set().union(*(per_commit[c] for c in set(tips.values())))
    worktree_files = _git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    tracked |= set(_git(repo, "ls-files", "-z").split("\0"))
    for name in worktree_files:
        if _is_dvc_file(name) and (repo / name).is_file():
            pairs = parse_dvc_file(name, (repo / name).read_text())
            if pairs is None:
                unreadable.append(("working tree", name))
            else:
                keep_pairs |= set(pairs)

    expanded: dict[str, set[str]] = {}
    unexpanded: set[str] = set()

    def expand(md5: str) -> set[str]:
        if md5 not in expanded:
            objs = {md5}
            path = cache / md5[:2] / md5[2:]
            if md5.endswith(".dir"):
                if path.is_file():
                    objs |= {e["md5"] for e in json.loads(path.read_text())}
                else:
                    unexpanded.add(md5)
            expanded[md5] = objs
        return expanded[md5]

    kept, stored = set(), set()
    for path, md5, kind in keep_pairs:
        kept |= expand(md5)
        if kind == "outs" and path not in tracked:   # a git-tracked output is `cache: false`
            stored |= expand(md5)
    tip_paths = {p for p, _, _ in keep_pairs}
    names: dict[str, set[str]] = defaultdict(set)
    for path, md5, _ in set().union(*per_commit.values()):
        for obj in expand(md5):
            names[obj].add(path)
    order = [c.id for c in CATEGORIES]
    category = {}
    for obj, paths in names.items():
        if obj not in kept:
            category[obj] = min({_path_category(p, tip_paths) for p in paths}, key=order.index)
    for obj in (set(local) | set(remote)) - kept - set(names):
        category[obj] = ORPHAN
    kept_unexpanded = {d for d in unexpanded if d in kept}
    return Inventory(kept=kept, category=category, local=local, remote=remote, tips=tips, unreadable=unreadable,
                     unexpanded=unexpanded, kept_unexpanded=kept_unexpanded, stored=stored)


def kept_absent(found: Inventory, store: dict[str, int]) -> tuple[list[str], list[str]]:
    """Kept objects the store lacks: (DVC-stored, the rest). An output DVC stores must be present; a stage
    dependency (code, labels, an input's .dir listing) or a git-tracked `cache: false` output need not be."""
    absent = sorted(found.kept - set(store))
    return [o for o in absent if o in found.stored], [o for o in absent if o not in found.stored]


def table(found: Inventory) -> str:
    """Objects and sizes per category: local, remote, and local only (no copy on the remote), in GiB."""
    loc, rem = found.local, found.remote
    groups: dict[str, set[str]] = defaultdict(set)
    for obj, cat in found.category.items():
        groups[cat].add(obj)
    titles = {c.id: c.title for c in CATEGORIES} | {ORPHAN: ORPHAN_TITLE}
    lines = [f"{'ID':4} {'category':56} {'objects':>8} {'local':>7} {'remote':>7} {'local only':>10}"]

    def row(cid: str, title: str, objs: set[str]) -> str:
        local = sum(loc.get(o, 0) for o in objs)
        remote = sum(rem.get(o, 0) for o in objs)
        only = sum(loc[o] for o in objs if o in loc and o not in rem)
        return f"{cid:4} {title[:56]:56} {len(objs):8} {local / GIB:7.2f} {remote / GIB:7.2f} {only / GIB:10.2f}"

    for cid in sorted(titles):
        if groups.get(cid):
            lines.append(row(cid, titles[cid], groups[cid]))
    lines.append(row("all", "All candidates", set(found.category)))
    lines.append(row("kept", "Kept: named at a local branch tip or in the working tree", found.kept))
    lines.append(row("sum", "Both stores, everything", set(loc) | set(rem)))
    return "\n".join(lines)


def report(found: Inventory) -> str:
    out = ["Inventory of the DVC cache and the remote (coffeecv.dvc_inventory, OPS-37). Sizes in GiB.",
           "Kept tips: " + ", ".join(f"{b} {c[:8]}" for b, c in sorted(found.tips.items())), "", table(found), ""]
    out.append(f"Commits with a DVC file that could not be read: {len(found.unreadable)}")
    out += [f"  {c} {name}" for c, name in found.unreadable]
    out.append(f".dir objects named but absent from the local cache (not expanded): {len(found.unexpanded)}, "
               f"kept {len(found.kept_unexpanded)}, on the remote {len(found.unexpanded & set(found.remote))}")
    out += [f"  {d}{' (kept)' if d in found.kept_unexpanded else ''}" for d in sorted(found.unexpanded)]
    for label, store in (("local cache", found.local), ("remote", found.remote)):
        stored, tracked = kept_absent(found, store)
        out.append(f"Kept objects absent from the {label}: {len(stored)} DVC-stored outputs, {len(tracked)} stage "
                   "dependencies or git-tracked outputs")
        out += [f"  {o}" for o in stored]
    return "\n".join(out) + "\n"


def remote_listing(repo: Path) -> dict[str, int]:
    """The default remote's objects, by one `find` over SSH; the URL is DVC's own config (config.local first)."""
    def config(key: str) -> str:
        return subprocess.run(["dvc", "config", key], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
    url = config(f"remote.{config('core.remote')}.url")
    parts = urlsplit(url)
    if parts.scheme != "ssh" or not parts.hostname:
        raise SystemExit(f"dvc_inventory: not an SSH remote: {url}; pass --remote-listing")
    host, path = parts.hostname, parts.path      # the host is the SSH alias; ~/.ssh/config gives user and port
    command = f"find {shlex.quote(path.rstrip('/') + '/files/md5')} -type f -printf '%P %s\\n'"
    listing = subprocess.run(["ssh", host, command], capture_output=True, text=True, check=True).stdout
    return read_listing(listing.splitlines())


def write_lists(found: Inventory, ids: set[str], out: Path) -> dict[str, int]:
    """The named categories' objects each store holds, as `files/md5/xx/yyyy` paths; never a kept one."""
    chosen = {o for o, cat in found.category.items() if cat in ids}
    assert not chosen & found.kept
    counts = {}
    for label, store in (("local", found.local), ("remote", found.remote)):
        objs = sorted(o for o in chosen if o in store)
        (out / f"list-{label}.txt").write_text("".join(f"files/md5/{o[:2]}/{o[2:]}\n" for o in objs))
        counts[label] = len(objs)
    return counts


def main(argv: list[str] | None = None) -> int:
    ids = [c.id for c in CATEGORIES] + [ORPHAN]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, default=Path("."), help="the repo (default: the current directory)")
    ap.add_argument("--out", type=Path, required=True, help="the directory the inventory is written to")
    ap.add_argument("--remote-listing", type=Path, default=None,
                    help="a listing of the remote, `<path> <size>` per line (default: `find` over SSH)")
    ap.add_argument("--list", default=None, help=f"categories to list objects of, comma-separated: {','.join(ids)}")
    args = ap.parse_args(argv)
    wanted = set(args.list.split(",")) if args.list else set()
    if wanted - set(ids):
        ap.error(f"unknown categories: {','.join(sorted(wanted - set(ids)))}")
    if args.remote_listing:
        with open(args.remote_listing) as f:
            remote = read_listing(f)
    else:
        remote = remote_listing(args.repo)
    found = take_inventory(args.repo, remote)
    args.out.mkdir(parents=True, exist_ok=True)
    text = report(found)
    (args.out / "inventory.txt").write_text(text)
    print(text, end="")
    if not wanted:
        return 0
    if found.unreadable or found.kept_unexpanded & set(found.remote):
        print("dvc_inventory: no list written: a commit could not be read, or a kept .dir is on the remote but not in "
              "the local cache (`dvc fetch` it), so the kept set is incomplete (OPS-37 R2, R4)")
        return 1
    counts = write_lists(found, wanted, args.out)
    print(f"Listed {','.join(sorted(wanted))}: {counts['local']} local objects, {counts['remote']} remote, in "
          f"{args.out}/list-local.txt, list-remote.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
