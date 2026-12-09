"""coffeecv.dvc_inventory (OPS-37 P1, D1, D15): every DVC object of the cache and the remote, kept or in a category.
Plain unittest on a small fake repo built here: a git repo with a few commits, .dvc files, a dvc.lock and a cache
holding .dir listings.

    python -m unittest discover -s tests -p 'test_dvc_inventory.py'
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from coffeecv import dvc_inventory as inv

GIB_HALF = 2 ** 29


def h(name: str, suffix: str = "") -> str:
    """A made-up object hash, readable in a failure message by the name it came from."""
    return hashlib.md5(name.encode()).hexdigest() + suffix


def dvc_file(path: str, md5: str) -> str:
    return f"outs:\n- md5: {md5}\n  size: 1\n  hash: md5\n  path: {path}\n"


def dvc_lock(stages: dict[str, tuple[list[tuple[str, str]], list[tuple[str, str]]]]) -> str:
    """A dvc.lock: stage -> (deps, outs), each a list of (path, md5)."""
    out = ["schema: '2.0'", "stages:"]
    for name, (deps, outs) in stages.items():
        out += [f"  {name}:", "    cmd: run"]
        for kind, entries in (("deps", deps), ("outs", outs)):
            if entries:
                out.append(f"    {kind}:")
                out += [f"    - path: {p}\n      hash: md5\n      md5: {m}\n      size: 1" for p, m in entries]
    return "\n".join(out) + "\n"


class FakeRepo:
    """A git repo with a DVC cache under .dvc/cache/files/md5."""

    def __init__(self, root: Path):
        self.root = root
        self.cache = root / ".dvc/cache/files/md5"
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t")
        self.git("config", "user.name", "t")
        self.git("config", "commit.gpgsign", "false")
        self.write(".gitignore", "/.dvc/cache/\n")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True,
                              check=True).stdout

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, message: str, **files: str) -> str:
        for rel, text in files.items():
            self.write(rel.replace("__", "/"), text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()

    def store(self, md5: str, size: int = 10, entries: list[tuple[str, str]] | None = None) -> None:
        """An object in the local cache: `size` bytes, or a .dir listing of (relpath, md5) entries."""
        path = self.cache / inv.object_path(md5)
        path.parent.mkdir(parents=True, exist_ok=True)
        if entries is None:
            with open(path, "wb") as f:
                f.truncate(size)            # sparse: a large size costs no disk
        else:
            path.write_text(json.dumps([{"md5": m, "relpath": r} for r, m in entries]))


def stored(md5: str) -> str:
    """An object's line in a list: its path relative to the store."""
    return f"files/md5/{inv.object_path(md5)}"


class Inventory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = FakeRepo(Path(self.tmp.name) / "repo")

    def take(self, remote: dict[str, int] | None = None) -> inv.Inventory:
        return inv.take_inventory(self.repo.root, remote or {})

    def test_an_object_named_only_by_an_older_commit_is_a_candidate_of_its_path_category(self):
        old, new = h("old photo"), h("new photo")
        self.repo.store(old)
        self.repo.store(new)
        self.repo.commit("one", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", old)})
        self.repo.commit("two", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", new)})
        found = self.take()
        self.assertEqual(found.category[old], "B")
        self.assertIn(new, found.kept)
        self.assertNotIn(new, found.category)

    def test_an_object_named_at_another_branch_tip_is_kept(self):
        mine, theirs = h("on main"), h("on the branch")
        self.repo.commit("one", **{"models__a.pt.dvc": dvc_file("a.pt", theirs)})
        self.repo.git("branch", "other")
        self.repo.commit("two", **{"models__a.pt.dvc": dvc_file("a.pt", mine)})
        self.assertLessEqual({mine, theirs}, self.take().kept)

    def test_a_stage_dependency_at_the_tip_is_kept_and_not_expected_in_a_store(self):
        code, out, old_code = h("code"), h("crops", ".dir"), h("old code")
        self.repo.store(out, entries=[("a.png", h("crop"))])
        self.repo.commit("one", **{"dvc.lock": dvc_lock({"crop": ([("coffeecv/x.py", old_code)],
                                                                  [("data/segcropped/pool", out)])}),
                                   "coffeecv__x.py": "v1\n"})
        dep_dir = h("an input's listing DVC never stored", ".dir")
        self.repo.commit("two", **{"dvc.lock": dvc_lock({"crop": ([("coffeecv/x.py", code), ("data/canonical", dep_dir)],
                                                                  [("data/segcropped/pool", out)])}),
                                   "coffeecv__x.py": "v2\n"})
        found = self.take()
        self.assertLessEqual({code, out, h("crop")}, found.kept)
        self.assertEqual(found.kept_absent(found.local), ([h("crop")], sorted([code, dep_dir])))
        self.assertEqual(found.category[old_code], "G")

    def test_a_git_tracked_output_is_not_expected_in_a_store(self):
        sidecar, weights = h("cache false json"), h("weights")
        self.repo.commit("one", **{"dvc.lock": dvc_lock({"fit": ([], [("models/m.json", sidecar),
                                                                      ("models/m.pt", weights)])}),
                                   "models__m.json": "{}\n"})
        self.assertEqual(self.take().kept_absent({}), ([weights], [sidecar]))

    def test_an_object_named_only_in_the_uncommitted_working_tree_is_kept(self):
        old, tip, wip = h("committed"), h("at the tip"), h("uncommitted")
        self.repo.commit("one", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", old)})
        self.repo.commit("two", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", tip)})
        self.repo.write("data/canonical/a.jpg.dvc", dvc_file("a.jpg", wip))
        self.repo.write("data/canonical/new.jpg.dvc", dvc_file("new.jpg", h("untracked")))
        found = self.take()
        self.assertLessEqual({tip, wip, h("untracked")}, found.kept)
        self.assertEqual(found.category[old], "B")

    def test_an_object_a_kept_and_an_old_dir_share_is_kept_and_the_rest_of_the_old_dir_is_a_candidate(self):
        shared, gone = h("shared crop"), h("superseded crop")
        old_dir, new_dir = h("pool v1", ".dir"), h("pool v2", ".dir")
        self.repo.store(old_dir, entries=[("a.png", shared), ("b.png", gone)])
        self.repo.store(new_dir, entries=[("a.png", shared)])
        self.repo.commit("one", **{"data__segcropped__pool.dvc": dvc_file("pool", old_dir)})
        self.repo.commit("two", **{"data__segcropped__pool.dvc": dvc_file("pool", new_dir)})
        found = self.take()
        self.assertIn(shared, found.kept)
        self.assertEqual((found.category[gone], found.category[old_dir]), ("A", "A"))
        self.assertNotIn(shared, found.category)

    def test_an_old_dir_held_only_by_the_remote_is_expanded_from_the_remote(self):
        shared, gone = h("shared crop"), h("superseded crop")
        old_dir, new_dir = h("pool v1", ".dir"), h("pool v2", ".dir")
        self.repo.store(new_dir, entries=[("a.png", shared)])
        self.repo.commit("one", **{"data__segcropped__pool.dvc": dvc_file("pool", old_dir)})
        self.repo.commit("two", **{"data__segcropped__pool.dvc": dvc_file("pool", new_dir)})
        listing = json.dumps([{"md5": shared, "relpath": "a.png"}, {"md5": gone, "relpath": "b.png"}])
        asked = []

        def read_remote(dirs):
            asked.append(sorted(dirs))
            return {old_dir: listing}

        found = inv.take_inventory(self.repo.root, {old_dir: 1, gone: 10, shared: 10}, read_remote)
        self.assertEqual(asked, [[old_dir]])
        self.assertEqual((found.category[gone], found.category[old_dir]), ("A", "A"))
        self.assertIn(shared, found.kept)
        self.assertEqual(found.unexpanded, set())

    def test_the_remote_readers_output_gives_each_dir_found_its_text(self):
        lines = ['ab/cdef.dir [{"md5": "x"}]', "12/3456.dir ", "not a path [1]"]
        self.assertEqual(inv.dir_texts(lines), {"abcdef.dir": '[{"md5": "x"}]'})

    def test_a_dir_neither_store_can_expand_is_reported(self):
        lost, unreadable = h("in no store", ".dir"), h("remote copy unreadable", ".dir")
        self.repo.commit("one", **{"data__segcropped__a.dvc": dvc_file("a", lost),
                                   "data__segcropped__b.dvc": dvc_file("b", unreadable)})
        self.repo.commit("two", **{"data__segcropped__a.dvc": dvc_file("a", h("a2")),
                                   "data__segcropped__b.dvc": dvc_file("b", h("b2"))})
        found = inv.take_inventory(self.repo.root, {unreadable: 1}, lambda dirs: {})
        self.assertEqual(found.unexpanded, {lost, unreadable})

    def test_an_object_named_by_paths_of_two_categories_goes_to_the_first_in_the_table(self):
        both = h("checkpoint")
        self.repo.commit("one", **{"outputs__best.pt.dvc": dvc_file("best.pt", both),
                                   "models__best.pt.dvc": dvc_file("best.pt", both)})
        self.repo.commit("two", **{"outputs__best.pt.dvc": dvc_file("best.pt", h("x")),
                                   "models__best.pt.dvc": dvc_file("best.pt", h("y"))})
        self.assertEqual(self.take().category[both], "C")

    def test_dataset_objects_split_by_whether_their_path_is_named_at_a_tip(self):
        original, removed = h("pre-strip original"), h("removed session photo")
        self.repo.commit("one", **{"dataset__live.dvc": dvc_file("live", original),
                                   "dataset__gone.dvc": dvc_file("gone", removed)})
        self.repo.git("rm", "-q", "dataset/gone.dvc")
        self.repo.commit("two", **{"dataset__live.dvc": dvc_file("live", h("stripped"))})
        found = self.take()
        self.assertEqual((found.category[original], found.category[removed]), ("D1", "D2"))

    def test_a_commit_whose_dvc_file_does_not_parse_is_reported(self):
        self.repo.commit("one", **{"dvc.lock": "stages: [unclosed\n"})
        bad = self.repo.git("rev-parse", "HEAD").strip()
        self.repo.commit("two", **{"dvc.lock": dvc_lock({})})
        self.assertEqual(self.take().unreadable, [(bad, "dvc.lock")])

    def test_an_object_in_a_store_that_no_commit_names_is_an_orphan(self):
        stray, remote_stray = h("stray"), h("remote stray")
        self.repo.store(stray, size=7)
        self.repo.commit("one", **{"models__a.pt.dvc": dvc_file("a.pt", h("model"))})
        found = self.take(remote={remote_stray: 5})
        self.assertEqual((found.category[stray], found.category[remote_stray]), ("O", "O"))
        self.assertEqual((found.local[stray], found.remote[remote_stray]), (7, 5))


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = FakeRepo(Path(self.tmp.name) / "repo")
        self.out = Path(self.tmp.name) / "out"
        self.old, self.new, self.stray = h("old photo"), h("new photo"), h("stray")
        for obj in (self.old, self.new, self.stray):
            self.repo.store(obj, size=GIB_HALF)
        self.repo.commit("one", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", self.old)})
        self.repo.commit("two", **{"data__canonical__a.jpg.dvc": dvc_file("a.jpg", self.new)})
        self.listing = Path(self.tmp.name) / "remote.txt"
        self.listing.write_text(f"files\nfiles/md5/{inv.object_path(self.new)} {GIB_HALF}\n"
                                f"files/md5/{inv.object_path(self.stray)} 1\n")

    def run_cli(self, *extra: str) -> tuple[int, str]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = inv.main(["--repo", str(self.repo.root), "--out", str(self.out),
                             "--remote-listing", str(self.listing), *extra])
        return code, stdout.getvalue()

    def test_the_table_gives_each_category_its_objects_and_sizes_per_store(self):
        code, _ = self.run_cli()
        self.assertEqual(code, 0)
        table = (self.out / "inventory.txt").read_text()
        self.assertRegex(table, r"\nB +.* +1 +0\.50 +0\.00 +0\.50 ")        # old: local only
        self.assertRegex(table, r"\nO +.* +1 +0\.50 +0\.00 +0\.00 ")        # stray: on both stores
        self.assertRegex(table, r"\nkept +.* +1 +0\.50 +0\.50 +0\.00\n")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["inventory.txt"])

    def test_the_table_gives_each_category_the_commits_that_name_it_and_the_newest(self):
        one = self.repo.git("rev-parse", "HEAD~1").strip()
        date = self.repo.git("log", "-1", "--format=%cs", one).strip()
        self.repo.commit("three", **{"data__canonical__b.jpg.dvc": dvc_file("b.jpg", self.old)})
        self.repo.git("rm", "-q", "data/canonical/b.jpg.dvc")
        self.repo.commit("four")
        three = self.repo.git("rev-parse", "HEAD~1").strip()
        self.run_cli()
        table = (self.out / "inventory.txt").read_text()
        self.assertRegex(table, rf"\nB +.* +1 +0\.50 +0\.00 +0\.50 +2 {three[:8]} {date}\n")
        self.assertRegex(table, r"\nO +.* 0\.00 +0 +-\n")
        self.assertIn(f"HEAD {self.repo.git('rev-parse', 'HEAD').strip()[:8]} names no candidate", table)

    def test_a_detached_head_naming_a_candidate_is_reported(self):
        self.repo.git("checkout", "-q", "--detach", "HEAD~1")        # names old, kept by no tip
        self.repo.write("data/canonical/a.jpg.dvc", dvc_file("a.jpg", h("uncommitted")))
        self.run_cli()
        self.assertIn("names candidates of B", (self.out / "inventory.txt").read_text())

    def test_list_writes_each_stores_objects_of_the_named_categories_and_nothing_kept(self):
        code, _ = self.run_cli("--list", "B,O")
        self.assertEqual(code, 0)
        self.assertEqual((self.out / "list-local.txt").read_text().split(), sorted([stored(self.old), stored(self.stray)]))
        self.assertEqual((self.out / "list-remote.txt").read_text().split(), [stored(self.stray)])

    def test_list_is_refused_while_a_commit_cannot_be_read(self):
        self.repo.git("checkout", "-q", "-b", "side", "HEAD~1")
        self.repo.commit("broken", **{"dvc.lock": "stages: [unclosed\n"})
        self.repo.git("checkout", "-q", "main")
        self.repo.git("branch", "-D", "side")
        self.repo.git("tag", "keep-it", "HEAD@{1}")
        code, printed = self.run_cli("--list", "B")
        self.assertEqual(code, 1)
        self.assertIn("could not be read", printed)
        self.assertFalse((self.out / "list-local.txt").exists())
        self.assertIn("dvc.lock", (self.out / "inventory.txt").read_text())

    def kept_dir_absent_locally(self) -> str:
        """A tip whose dvc.lock names a dependency's .dir that the local cache lacks."""
        missing = h("dependency listing", ".dir")
        self.repo.commit("three", **{"dvc.lock": dvc_lock({"s": ([("data/canonical", missing)], [])})})
        return missing

    def test_list_is_refused_while_a_kept_dir_is_on_the_remote_only(self):
        missing = self.kept_dir_absent_locally()
        with open(self.listing, "a") as f:
            f.write(f"{stored(missing)} 1\n")
        code, printed = self.run_cli("--list", "B")
        self.assertEqual(code, 1)
        self.assertIn(missing, (self.out / "inventory.txt").read_text())
        self.assertFalse((self.out / "list-local.txt").exists())

    def test_a_kept_dir_on_the_remote_only_is_read_from_the_remote_and_does_not_block_a_list(self):
        missing = self.kept_dir_absent_locally()
        remote_dirs = Path(self.tmp.name) / "remote-md5"
        (remote_dirs / inv.object_path(missing)).parent.mkdir(parents=True)
        (remote_dirs / inv.object_path(missing)).write_text(json.dumps([{"md5": self.old, "relpath": "a.jpg"}]))
        with open(self.listing, "a") as f:
            f.write(f"{stored(missing)} 1\n")
        code, _ = self.run_cli("--list", "B", "--remote-dirs", str(remote_dirs))
        self.assertEqual(code, 0)
        self.assertEqual((self.out / "list-local.txt").read_text(), "")   # old is kept through the .dir

    def test_a_kept_dir_in_neither_store_is_reported_and_does_not_block_a_list(self):
        missing = self.kept_dir_absent_locally()
        code, _ = self.run_cli("--list", "B")
        self.assertEqual(code, 0)
        self.assertIn(f"{missing} (kept)", (self.out / "inventory.txt").read_text())

    def test_a_kept_object_in_a_listed_category_refuses_every_list(self):
        found = inv.take_inventory(self.repo.root, {})
        found.category[self.new] = "B"                 # an inventory gone wrong: a kept object as a candidate
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, self.new):
            inv.write_lists(found, {"B"}, self.out)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_an_unknown_category_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_cli("--list", "B,Z")



if __name__ == "__main__":
    unittest.main()
