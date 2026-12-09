"""Inventory of the DVC cache and the remote: what is kept, and every other object by category (OPS-37 decisions
D1, D5, D15).

    python -m coffeecv.dvc_inventory --out DIR [--repo PATH] [--remote-listing FILE] [--remote-dirs DIR]
                                     [--list A,B,...]

Read-only. It parses every dvc.lock and .dvc file of every commit (all refs) and of the working tree, expands each
.dir from the local cache or, when the local cache lacks it, from the remote (after OPS-37 P4 deletes old .dir
objects locally, P5's inventory still needs them), and ties each object to the output paths that name it. Kept
(decision D1) is every object named, as an output or a stage dependency, at the tip of a local branch or in the
working tree; every other object of either store is a candidate, in the category of the paths that name it
(`CATEGORIES`, a path rule each), or O when no commit names it. The stores are read from their files, never from
DVC's status (R3): the local cache by walking `.dvc/cache/files/md5`, the remote by one `find` over SSH (or a listing
file given with --remote-listing) and its .dir objects by one SSH session of `cat`s (or from a directory given with
--remote-dirs; none is read with --remote-listing alone).

It writes into --out only: `inventory.txt` (the table: per category its objects, sizes per store, the commits naming
it and the newest of them; whether HEAD names a candidate; the commits it could not read; the kept objects absent
from a store) and, with --list, `list-local.txt` and `list-remote.txt`, the named categories' objects each store
holds, one `files/md5/xx/yyyy` path per line, for the deletions of OPS-37 P4 and P5. A list is refused while a commit
could not be read or a kept .dir is on the remote but neither store's copy could be read: the kept set would then be
incomplete (R2, R4). Every .dir neither store expands is reported; a kept one in neither store does not block, as
nothing can expand it. On 2026-12-09 there were five, all stage dependencies' listings DVC never stored (old
data/canonical, dataset/ood_negatives, third_party/...).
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
from typing import Callable, NamedTuple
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


# The ticket's categories (OPS-37 section 2), in precedence order. G takes every path the others do not. The
# category ids are the ticket's table's: category D1 and D2 are not decisions D1 and D2 of its decision log.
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

RemoteReader = Callable[[list[str]], dict[str, str]]   # .dir objects -> the text of those it could read


class Named(NamedTuple):
    """An object a DVC file names: at `path`, as an output ("outs") or a stage dependency ("deps")."""
    path: str
    md5: str
    kind: str


@dataclass
class Inventory:
    kept: set[str]                       # objects named at a kept tip or in the working tree
    category: dict[str, str]             # every other object of a store or a commit -> category id
    local: dict[str, int]                # object -> size, the local cache's files
    remote: dict[str, int]               # object -> size, the remote's files
    tips: dict[str, str]                 # kept branch -> commit
    unreadable: list[tuple[str, str]]    # (commit or "working tree", file) DVC files that did not parse
    unexpanded: set[str] = field(default_factory=set)   # .dir objects named somewhere neither store expands
    from_remote: set[str] = field(default_factory=set)  # .dir objects absent locally, expanded from the remote
    stored: set[str] = field(default_factory=set)  # kept objects DVC stores: outputs at a kept tip, not git-tracked
    naming: dict[str, set[str]] = field(default_factory=dict)  # category -> the commits naming an object of it
    commit_dates: dict[str, tuple[int, str]] = field(default_factory=dict)  # commit -> (rank, newest first; date)
    head: str = ""                                   # HEAD's commit
    head_names: set[str] = field(default_factory=set)  # the categories HEAD names an object of

    @property
    def kept_unexpanded(self) -> set[str]:
        return self.unexpanded & self.kept

    @property
    def kept_set_incomplete(self) -> bool:
        """A commit could not be read, or a kept .dir the remote holds could not be expanded (R2, R4)."""
        return bool(self.unreadable or self.kept_unexpanded & set(self.remote))

    def kept_absent(self, store: dict[str, int]) -> tuple[list[str], list[str]]:
        """Kept objects the store lacks: (DVC-stored, the rest). An output DVC stores must be present; a stage
        dependency (code, labels, an input's .dir listing) or a git-tracked `cache: false` output need not be."""
        absent = sorted(self.kept - set(store))
        return [o for o in absent if o in self.stored], [o for o in absent if o not in self.stored]

    def newest_naming(self, category_id: str) -> str | None:
        commits = self.naming.get(category_id)
        return min(commits, key=lambda c: self.commit_dates[c][0]) if commits else None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def object_path(md5: str) -> str:
    """An object's path in a store, relative to its files/md5: `xx/yyyy`."""
    return f"{md5[:2]}/{md5[2:]}"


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


def parse_dvc_file(name: str, text: str) -> list[Named] | None:
    """What a dvc.lock or .dvc file names; None if it does not parse."""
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
        return [Named(posixpath.normpath(posixpath.join(base, e["path"])), e["md5"], kind)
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


def take_inventory(repo: Path, remote: dict[str, int], read_remote: RemoteReader | None = None) -> Inventory:
    """`read_remote(dirs)` gives the text of those of `dirs` (.dir objects named somewhere, absent from the local
    cache, listed on the remote) it can read from the remote; a .dir neither store gives is reported unexpanded."""
    repo = Path(repo)
    cache = repo / ".dvc/cache/files/md5"
    local = list_cache(cache)
    # A file's paths are relative to its directory, so one blob in two directories names two sets of paths.
    blobs: dict[tuple[str, str], list[Named] | None] = {}
    unreadable: list[tuple[str, str]] = []
    tips = dict(line.split() for line in
                _git(repo, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads").splitlines())
    named_by: dict[str, set[Named]] = {}     # commit -> what its DVC files name
    tracked: set[str] = set()                # every file a kept tip tracks
    for commit in _git(repo, "rev-list", "--all").split():
        named = named_by[commit] = set()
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
                named |= set(blobs[key])
    kept_named = set().union(*(named_by[c] for c in set(tips.values())))
    worktree_files = _git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    tracked |= set(_git(repo, "ls-files", "-z").split("\0"))
    for name in worktree_files:
        if _is_dvc_file(name) and (repo / name).is_file():
            named = parse_dvc_file(name, (repo / name).read_text())
            if named is None:
                unreadable.append(("working tree", name))
            else:
                kept_named |= set(named)

    named_dirs = {n.md5 for n in set().union(kept_named, *named_by.values()) if n.md5.endswith(".dir")}
    remote_only = sorted(d for d in named_dirs if d in remote and not (cache / object_path(d)).is_file())
    remote_text = read_remote(remote_only) if read_remote and remote_only else {}
    expanded: dict[str, set[str]] = {}
    unexpanded: set[str] = set()
    from_remote: set[str] = set()

    def expand(md5: str) -> set[str]:
        if md5 not in expanded:
            objs = {md5}
            path = cache / object_path(md5)
            if md5.endswith(".dir"):
                is_local = path.is_file()
                try:
                    objs |= {e["md5"] for e in json.loads(path.read_text() if is_local else remote_text.get(md5))}
                except (TypeError, ValueError, KeyError):
                    unexpanded.add(md5)
                else:
                    if not is_local:
                        from_remote.add(md5)
            expanded[md5] = objs
        return expanded[md5]

    kept, stored = set(), set()
    for n in kept_named:
        kept |= expand(n.md5)
        if n.kind == "outs" and n.path not in tracked:   # a git-tracked output is `cache: false`
            stored |= expand(n.md5)
    tip_paths = {n.path for n in kept_named}
    paths_of: dict[str, set[str]] = defaultdict(set)    # object -> every path any commit names it at
    for n in set().union(*named_by.values()):
        for obj in expand(n.md5):
            paths_of[obj].add(n.path)
    order = [c.id for c in CATEGORIES]
    category = {}
    for obj, paths in paths_of.items():
        if obj not in kept:
            category[obj] = min({_path_category(p, tip_paths) for p in paths}, key=order.index)
    for obj in (set(local) | set(remote)) - kept - set(paths_of):
        category[obj] = ORPHAN

    categories_of_md5: dict[str, set[str]] = {}
    naming: dict[str, set[str]] = defaultdict(set)
    categories_of_commit: dict[str, set[str]] = {}
    for commit, named in named_by.items():
        cats = categories_of_commit[commit] = set()
        for n in named:
            if n.md5 not in categories_of_md5:
                categories_of_md5[n.md5] = {category[o] for o in expand(n.md5) if o in category}
            cats |= categories_of_md5[n.md5]
        for cat in cats:
            naming[cat].add(commit)
    # --date-order puts a child before its parent even when both have the same commit time.
    commit_dates = {c: (rank, d) for rank, (c, d) in
                    enumerate(line.split() for line in
                              _git(repo, "log", "--all", "--date-order", "--format=%H %cs").splitlines())}
    head = _git(repo, "rev-parse", "HEAD").strip()
    return Inventory(kept=kept, category=category, local=local, remote=remote, tips=tips, unreadable=unreadable,
                     unexpanded=unexpanded, from_remote=from_remote, stored=stored, naming=dict(naming),
                     commit_dates=commit_dates, head=head, head_names=categories_of_commit.get(head, set()))


def table(inventory: Inventory) -> str:
    """Per category: objects and sizes (local, remote, and local only: no copy on the remote, in GiB), the commits
    naming it and the newest of them."""
    groups: dict[str, set[str]] = defaultdict(set)
    for obj, cat in inventory.category.items():
        groups[cat].add(obj)
    titles = {c.id: c.title for c in CATEGORIES} | {ORPHAN: ORPHAN_TITLE}
    lines = [f"{'ID':4} {'category':56} {'objects':>8} {'local':>7} {'remote':>7} {'local only':>10} "
             f"{'commits':>7} newest naming commit"]

    def row(cid: str, title: str, objs: set[str]) -> str:
        local = sum(inventory.local.get(o, 0) for o in objs)
        remote = sum(inventory.remote.get(o, 0) for o in objs)
        local_only = sum(inventory.local[o] for o in objs if o in inventory.local and o not in inventory.remote)
        return (f"{cid:4} {title[:56]:56} {len(objs):8} {local / GIB:7.2f} {remote / GIB:7.2f} "
                f"{local_only / GIB:10.2f}")

    for cid in sorted(titles):
        if groups.get(cid):
            newest = inventory.newest_naming(cid)
            when = f"{newest[:8]} {inventory.commit_dates[newest][1]}" if newest else "-"
            lines.append(f"{row(cid, titles[cid], groups[cid])} {len(inventory.naming.get(cid, ())):7} {when}")
    lines.append(row("all", "All candidates", set(inventory.category)))
    lines.append(row("kept", "Kept: named at a local branch tip or in the working tree", inventory.kept))
    lines.append(row("sum", "Both stores, everything", set(inventory.local) | set(inventory.remote)))
    return "\n".join(lines)


def report(inventory: Inventory) -> str:
    head_names = inventory.head_names
    out = ["Inventory of the DVC cache and the remote (coffeecv.dvc_inventory, OPS-37). Sizes in GiB.",
           "Kept tips: " + ", ".join(f"{b} {c[:8]}" for b, c in sorted(inventory.tips.items())),
           f"HEAD {inventory.head[:8]} " + (f"names candidates of {', '.join(sorted(head_names))}" if head_names
                                            else "names no candidate"),
           "", table(inventory), ""]
    out.append(f"Commits with a DVC file that could not be read: {len(inventory.unreadable)}")
    out += [f"  {c} {name}" for c, name in inventory.unreadable]
    out.append(f".dir objects absent from the local cache, expanded from the remote: {len(inventory.from_remote)}")
    out.append(f".dir objects named that neither store expands: {len(inventory.unexpanded)}, "
               f"kept {len(inventory.kept_unexpanded)}, on the remote {len(inventory.unexpanded & set(inventory.remote))}")
    out += [f"  {d}{' (kept)' if d in inventory.kept else ''}" for d in sorted(inventory.unexpanded)]
    for label, store in (("local cache", inventory.local), ("remote", inventory.remote)):
        stored, not_stored = inventory.kept_absent(store)
        out.append(f"Kept objects absent from the {label}: {len(stored)} DVC-stored outputs, {len(not_stored)} stage "
                   "dependencies or git-tracked outputs")
        out += [f"  {o}" for o in stored]
    return "\n".join(out) + "\n"


def ssh_remote(repo: Path) -> tuple[str, str]:
    """The default remote's SSH host and its files/md5 directory, from DVC's own config (config.local first)."""
    def config(key: str) -> str:
        return subprocess.run(["dvc", "config", key], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
    url = config(f"remote.{config('core.remote')}.url")
    parts = urlsplit(url)
    if parts.scheme != "ssh" or not parts.hostname:
        raise SystemExit(f"dvc_inventory: not an SSH remote: {url}; pass --remote-listing")
    return parts.hostname, parts.path.rstrip("/") + "/files/md5"   # the host is the SSH alias; ~/.ssh/config


def remote_listing(host: str, md5_dir: str) -> dict[str, int]:
    """The remote's objects, by one `find` over SSH."""
    command = f"find {shlex.quote(md5_dir)} -type f -printf '%P %s\\n'"
    listing = subprocess.run(["ssh", host, command], capture_output=True, text=True, check=True).stdout
    return read_listing(listing.splitlines())


def ssh_dir_reader(host: str, md5_dir: str) -> RemoteReader:
    """A reader of .dir objects from the remote, by one SSH session of `cat`s, read-only. A .dir is one line of
    JSON; each comes back as `<xx/yyyy> <text>` on its own line, a missing one as its path alone."""
    def read(dirs: list[str]) -> dict[str, str]:
        script = f"cd {shlex.quote(md5_dir)} && while read -r p; do printf '%s ' \"$p\"; cat -- \"$p\"; echo; done"
        paths = "".join(f"{object_path(d)}\n" for d in dirs)
        out = subprocess.run(["ssh", host, script], input=paths, capture_output=True, text=True, check=True).stdout
        return dir_texts(out.splitlines())
    return read


def dir_texts(lines) -> dict[str, str]:
    """`<xx/yyyy> <text>` lines -> {xxyyyy: text}; a line without text (a missing file) is left out."""
    texts = {}
    for line in lines:
        rel, _, text = line.partition(" ")
        if (key := object_key(rel)) and text.strip():
            texts[key] = text
    return texts


def local_dir_reader(md5_dir: Path) -> RemoteReader:
    """A reader of .dir objects from a directory laid out as a store's files/md5 (a copy or mount of the remote)."""
    def read(dirs: list[str]) -> dict[str, str]:
        paths = {d: md5_dir / object_path(d) for d in dirs}
        return {d: p.read_text() for d, p in paths.items() if p.is_file()}
    return read


def write_lists(inventory: Inventory, ids: set[str], out: Path) -> dict[str, int]:
    """The named categories' objects each store holds, as `files/md5/xx/yyyy` paths; never a kept one."""
    chosen = {o for o, cat in inventory.category.items() if cat in ids}
    if kept := sorted(chosen & inventory.kept):      # the last guard before a deletion list: never run without it
        raise ValueError(f"dvc_inventory: kept objects in a listed category, no list written: {' '.join(kept)}")
    counts = {}
    for label, store in (("local", inventory.local), ("remote", inventory.remote)):
        objs = sorted(o for o in chosen if o in store)
        (out / f"list-{label}.txt").write_text("".join(f"files/md5/{object_path(o)}\n" for o in objs))
        counts[label] = len(objs)
    return counts


def main(argv: list[str] | None = None) -> int:
    ids = [c.id for c in CATEGORIES] + [ORPHAN]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, default=Path("."), help="the repo (default: the current directory)")
    ap.add_argument("--out", type=Path, required=True, help="the directory the inventory is written to")
    ap.add_argument("--remote-listing", type=Path, default=None,
                    help="a listing of the remote, `<path> <size>` per line (default: `find` over SSH)")
    ap.add_argument("--remote-dirs", type=Path, default=None,
                    help="a directory laid out as the remote's files/md5, to read .dir objects absent locally from "
                         "(default: `cat` over SSH, or none with --remote-listing)")
    ap.add_argument("--list", default=None, help=f"categories to list objects of, comma-separated: {','.join(ids)}")
    args = ap.parse_args(argv)
    wanted = set(args.list.split(",")) if args.list else set()
    if wanted - set(ids):
        ap.error(f"unknown categories: {','.join(sorted(wanted - set(ids)))}")
    read_remote = local_dir_reader(args.remote_dirs) if args.remote_dirs else None
    if args.remote_listing:
        with open(args.remote_listing) as f:
            remote = read_listing(f)
    else:
        host, md5_dir = ssh_remote(args.repo)
        remote = remote_listing(host, md5_dir)
        read_remote = read_remote or ssh_dir_reader(host, md5_dir)
    inventory = take_inventory(args.repo, remote, read_remote)
    args.out.mkdir(parents=True, exist_ok=True)
    text = report(inventory)
    (args.out / "inventory.txt").write_text(text)
    print(text, end="")
    if not wanted:
        return 0
    if inventory.kept_set_incomplete:
        print("dvc_inventory: no list written: a commit could not be read, or a kept .dir is on the remote but could "
              "not be read from either store, so the kept set is incomplete (OPS-37 R2, R4)")
        return 1
    counts = write_lists(inventory, wanted, args.out)
    print(f"Listed {','.join(sorted(wanted))}: {counts['local']} local objects, {counts['remote']} remote, in "
          f"{args.out}/list-local.txt, list-remote.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
