"""scripts/deploy_webapp.sh's model-picture check (ticket OPS-27, plan P2): check_model_picture runs
webapp/deploy/model_picture.py from each host's release on one JPEG XL, compares here, and fails over 1 level or when
the check cannot run (D3, D5, D7, D9). Plain unittest.

    python -m unittest tests.test_deploy_model_picture -v

The deploy script is sourced, not run, and check_model_picture called as the deploy calls it, with HOST=local and
FRONT_HOST=local against two scratch roots, as scripts/rehearse_deploy_local.sh drives it (sudo and systemd-run
stubbed the same way). Each host's release is a stub: a coffeecv whose load_canonical reads the "photo", a saved
numpy array, and edits it per host, so the two hosts' pictures differ as a test needs.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._tiers import real_data

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "deploy_webapp.sh"

STUBS = {
    "sudo": '#!/usr/bin/env bash\n[[ "${1:-}" == -n ]] && shift\nexec "$@"\n',
    # As the rehearsal's: the command in its working directory with its -E variables, no sandbox, no caps.
    "systemd-run": """#!/usr/bin/env bash
envs=() wd=.
while (( $# )); do
  case $1 in
    --wait|--pipe|--collect|--quiet|--uid=*|--gid=*|--nice=*) shift ;;
    --working-directory=*) wd=${1#*=}; shift ;;
    -p) shift 2 ;;
    -E) envs+=("$2"); shift 2 ;;
    *) break ;;
  esac
done
cd "$wd" && exec env "${envs[@]}" "$@"
""",
}

READ_BACK = """import io
import numpy as np


def load_canonical(data):
    picture = np.load(io.BytesIO(data)).copy()
{edit}
    return picture
"""


def picture(h: int = 40, w: int = 52, seed: int = 0) -> np.ndarray:
    """A model picture; 40 x 52 cuts the edge tiles of a 16 px grid short on both sides. Values kept within 2..253 so
    a test's edit stays in range."""
    return np.random.default_rng(seed).integers(2, 254, (h, w, 3), dtype=np.uint8)


@real_data   # no real photo, but each test starts Python four to eight times: ~1.5 s each, ~11 s in all
class CheckModelPicture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.stubs = self.tmp / "stubs"
        self.stubs.mkdir()
        for name, text in STUBS.items():
            (self.stubs / name).write_text(text)
            (self.stubs / name).chmod(0o755)
        self.vm_root, self.fe_root = self.tmp / "vm" / "coffee-cv", self.tmp / "fe" / "coffee-cv"
        self.photo = self.tmp / "PXL_smoke.jpg.jxl"
        self.save(picture())

    def save(self, pic: np.ndarray) -> None:
        buf = io.BytesIO()
        np.save(buf, pic)
        self.photo.write_bytes(buf.getvalue())

    def release(self, root: Path, release_id: str, read_back: str | None = "", current: bool = True,
                venv: bool = True) -> None:
        """A release on a host: its venv's python (this interpreter) and a coffeecv whose load_canonical runs `edit`
        on the picture, beside a coffeecv/readback.py; with read_back None, no readback.py and a load_canonical that
        must not be called (a release from before ML-37, which has ML-19's load_canonical, D6)."""
        r = root / "releases" / release_id
        (r / "coffeecv").mkdir(parents=True)
        (r / "coffeecv" / "__init__.py").write_text("")
        (r / "coffeecv" / "canonical.py").write_text(
            "def load_canonical(data):\n    raise RuntimeError('a release before ML-37 read back')\n"
            if read_back is None else READ_BACK.format(edit="    " + (read_back or "pass")))
        if read_back is not None:
            (r / "coffeecv" / "readback.py").write_text("")
        if venv:
            (r / ".venv" / "bin").mkdir(parents=True)
            python = r / ".venv" / "bin" / "python"
            python.write_text(f'#!/usr/bin/env bash\nexec {sys.executable} "$@"\n')
            python.chmod(0o755)
        if current:
            (root / "current").symlink_to(r)

    def check(self, release: str = "current", **extra_env: str) -> subprocess.CompletedProcess:
        env = {**os.environ, **extra_env, "HOST": "local", "FRONT_HOST": "local", "APP_ROOT": str(self.vm_root),
               "FRONT_APP_ROOT": str(self.fe_root), "APP_USER": "test", "FRONT_USER": "test",
               "STUB_PATH": str(self.stubs), "LOCAL_PY": sys.executable, "DEPLOY_SCRATCH": str(self.tmp / "scratch")}
        return subprocess.run(["bash", "-c", 'source "$1"; shift; check_model_picture "$@"', "_", str(SCRIPT),
                               release, str(self.photo)], env=env, cwd=self.tmp, capture_output=True, text=True,
                              timeout=120)

    def test_equal_pictures_pass_at_0(self):
        self.release(self.vm_root, "r1")
        self.release(self.fe_root, "r1")
        r = self.check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"model picture  front  52 x 40 x 3, sha256 [0-9a-f]{64}, peak \d+ MB")
        self.assertRegex(r.stdout, r"model picture  host   52 x 40 x 3, sha256 [0-9a-f]{64}, peak \d+ MB")
        self.assertIn("largest difference 0, 0 samples differ in 0 of 12 tiles", r.stdout)
        self.assertNotIn("FAIL", r.stdout)

    def test_a_staged_release_one_sample_off_by_1_passes_off_by_2_fails(self):
        """The check before the stop names the staged release, not current; the host's picture has one sample of the
        bottom-right edge tile off, fetched in round two from both."""
        for step, rc in ((1, 0), (2, 1)):
            with self.subTest(step=step):
                shutil.rmtree(self.vm_root, ignore_errors=True)
                shutil.rmtree(self.fe_root, ignore_errors=True)
                self.release(self.vm_root, "staged", f"picture[38, 50, 1] += {step}", current=False)
                self.release(self.fe_root, "staged", current=False)
                r = self.check("staged")
                self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
                self.assertIn("the hashes differ in 1 tile: those fetched from both", r.stdout)
                self.assertIn(f"largest difference {step}, 1 samples differ in 1 of 12 tiles", r.stdout)
                self.assertEqual("FAIL" in r.stdout, step == 2, r.stdout)

    def test_more_differing_tiles_than_fetched_fail_with_no_second_round(self):
        """Every tile of 41 x 49 off by 1: 2,009 differing tiles, over the 2,000 the check fetches (MAX_TILES)."""
        self.save(picture(656, 784))
        self.release(self.vm_root, "r1", "picture += 1")
        self.release(self.fe_root, "r1")
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAIL: model picture: too many differing tiles: 2009, over the 2000 fetched at most", r.stdout)
        self.assertNotIn("fetched from both", r.stdout)

    def test_the_most_differing_tiles_fetched_is_overridden_by_the_environment(self):
        """DEPLOY_MODEL_PICTURE_MAX_TILES: every one of the 12 tiles off by 1, over a limit of 11, under one of 12."""
        self.release(self.vm_root, "r1", "picture += 1")
        self.release(self.fe_root, "r1")
        r = self.check(DEPLOY_MODEL_PICTURE_MAX_TILES="11")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAIL: model picture: too many differing tiles: 12, over the 11 fetched at most", r.stdout)
        r = self.check(DEPLOY_MODEL_PICTURE_MAX_TILES="12")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("largest difference 1, 6240 samples differ in 12 of 12 tiles", r.stdout)

    def test_a_read_back_that_crashes_on_one_host_is_a_failure(self):
        self.release(self.vm_root, "r1", "raise RuntimeError('libjxl says no')")
        self.release(self.fe_root, "r1")
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAIL: model picture: the check cannot run: describe on the host failed", r.stdout)
        self.assertIn("libjxl says no", r.stdout)

    def test_both_releases_from_before_the_read_back_are_a_note(self):
        self.release(self.vm_root, "r0", read_back=None)
        self.release(self.fe_root, "r0", read_back=None)
        r = self.check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("model picture  skipped: front's release: no coffeecv.readback", r.stdout)

    def test_a_release_without_a_venv_is_a_failure(self):
        """Every release a rollback can reach has a venv on both hosts (the front's since its first, OPS-15): one
        without is incomplete, not from before the read-back (D9)."""
        self.release(self.vm_root, "r1")
        self.release(self.fe_root, "r1", venv=False)
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAIL: model picture: the check cannot run: describe on the front failed", r.stdout)
        self.assertIn("no release venv", r.stdout)

    def test_one_release_from_before_the_read_back_is_a_failure(self):
        self.release(self.vm_root, "r1")
        self.release(self.fe_root, "r0", read_back=None)
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAIL: model picture: the check cannot run on the front's release", r.stdout)


class WhereTheDeployRunsIt(unittest.TestCase):
    """D3: a full deploy (and --stage-only) checks the staged release on both hosts after stage_front and before
    make_room, the first step that stops anything, and dies there on a failure; verify checks both hosts' current,
    a failure one more of its fails (D1)."""

    SCRIPT = SCRIPT.read_text()

    def test_the_check_before_the_stop_comes_between_stage_front_and_make_room(self):
        main = self.SCRIPT[self.SCRIPT.index('REF=$1 MODEL=$2'):].splitlines()
        steps = [ln.split()[0] for ln in main if ln and not ln[0].isspace() and ln.split()[0] in
                 ("stage_front", "check_model_picture", "make_room")]
        self.assertEqual(steps, ["stage_front", "check_model_picture", "make_room"])
        call = next(ln for ln in main if ln.startswith("check_model_picture"))
        self.assertIn('"$ID"', call)
        self.assertIn("|| die", call)

    def test_verify_checks_current_and_counts_a_failure(self):
        verify = self.SCRIPT[self.SCRIPT.index("verify() {"):self.SCRIPT.index("on_verify_failure() {")]
        call = next(ln for ln in verify.splitlines() if "check_model_picture" in ln)
        self.assertIn("check_model_picture current", call)
        self.assertIn("fails=$((fails + 1))", call)

    def test_the_help_names_the_check(self):
        r = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True,
                           env={**os.environ, "APP_USER": "test", "FRONT_USER": "test"})
        self.assertIn("model picture", r.stdout)
        self.assertIn("DEPLOY_MODEL_PICTURE_MAX_TILES", r.stdout)
        self.assertTrue(r.stdout.rstrip().endswith("a flip only if it is enabled."), "the whole header comment")


if __name__ == "__main__":
    unittest.main()
