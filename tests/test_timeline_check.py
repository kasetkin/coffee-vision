"""--verify's check that its timeline is written (ticket OPS-3 D14, plan P5), against a fake front. Plain unittest.

    python -m unittest tests.test_timeline_check

webapp/deploy/timeline_check.py posts verify's timeline through the domain and finds it in the check service's log.
Here the front is the real check service on loopback, with no nginx and no inference host: what it accepts is the
schema's, and what it writes is its log file. The deploy script's own wiring is checked as text.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
sys.path.insert(0, str(REPO / "webapp" / "front"))
import check_service  # noqa: E402
import timeline_check  # noqa: E402

from coffeecv import timeline_schema  # noqa: E402

RID = uuid.uuid4().hex


class TimelineCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log_dir = Path(tempfile.mkdtemp(prefix="timeline-check-"))
        cls.addClassCleanup(shutil.rmtree, cls.log_dir, ignore_errors=True)
        cls.front = check_service.make_server(("127.0.0.1", 0), "http://127.0.0.1:9", cls.log_dir)
        threading.Thread(target=cls.front.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.front.server_close)
        cls.addClassCleanup(cls.front.shutdown)
        cls.url = f"http://127.0.0.1:{cls.front.server_address[1]}"

    def run_post(self, url: str | None = None) -> tuple[str | None, list[str]]:
        said = []
        return timeline_check.post(url or self.url, RID, said.append), said

    def log(self) -> list[str]:
        return (self.log_dir / check_service.LOG_FILE).read_text().splitlines()

    def test_the_timeline_is_one_the_schema_accepts_marked_as_the_deploys(self):
        sent = timeline_schema.check(timeline_check.timeline(RID), set())
        self.assertEqual(sent["probe"], timeline_schema.PROBE)
        self.assertEqual(timeline_check.PROBE_HEADER, check_service.PROBE_HEADER)

    def test_posted_then_found(self):
        written, said = self.run_post()
        self.assertEqual(said, ["ok    public POST /timeline: 204"])
        self.assertRegex(written, r"^[0-9a-f]{32}$")
        self.assertTrue(timeline_check.found(self.log(), written, RID))
        line = next(json.loads(ln) for ln in self.log() if written in ln)
        self.assertEqual(line["probe"], "verify", "the POST was not marked as the deploy's")

    def test_not_found_for_another_photo_or_another_timeline(self):
        written, _ = self.run_post()
        self.assertFalse(timeline_check.found(self.log(), written, uuid.uuid4().hex))
        self.assertFalse(timeline_check.found(self.log(), uuid.uuid4().hex, RID))
        self.assertFalse(timeline_check.found(["not json", "[]", json.dumps({"kind": "timeline"})], written, RID))

    def test_a_refused_timeline_fails(self):
        with mock.patch.object(timeline_check, "timeline", lambda rid, version: {"v": 1}):
            written, said = self.run_post()
        self.assertIsNone(written)
        self.assertEqual(said, ["FAIL  public POST /timeline: got '400', want '204'"])

    def test_a_front_from_before_ops8_takes_version_2(self):   # the rollback to 7afc5f3 failed on this (plan P7)
        version_2_only = lambda body, examples: timeline_schema.check(json.loads(body), examples, (2,))  # noqa: E731
        with mock.patch.object(timeline_schema, "parse", version_2_only):
            self.assertEqual(self.run_post()[1], ["FAIL  public POST /timeline: got '400', want '204'"])
            said = []
            written = timeline_check.post(self.url, RID, said.append, version=2)
        self.assertEqual(said, ["ok    public POST /timeline: 204"])
        self.assertTrue(timeline_check.found(self.log(), written, RID))

    def test_each_version_the_schema_reads_is_one_it_accepts(self):
        for version in timeline_schema.READ_VERSIONS:
            with self.subTest(version=version):
                sent = timeline_schema.check(timeline_check.timeline(RID, version), set(), (version,))
                self.assertEqual(sent["v"], version)

    def test_a_front_without_timelines_or_unreachable_fails(self):
        with mock.patch.object(timeline_schema, "parse", side_effect=timeline_schema.Invalid("x")):
            self.assertIsNone(self.run_post()[0])
        written, said = self.run_post(f"http://127.0.0.1:{check_service_free_port()}")
        self.assertIsNone(written)
        self.assertTrue(said[0].startswith("FAIL  public POST /timeline: got 'no answer"), said)

    def test_the_command_line(self):
        out = subprocess.run([sys.executable, str(REPO / "webapp/deploy/timeline_check.py"), "post", "--url", self.url,
                              "--request-id", RID], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        written = re.search(r"^TIMELINE_ID=([0-9a-f]{32})$", out.stdout, re.M)[1]
        for rid, code in ((RID, 0), (uuid.uuid4().hex, 1)):
            with self.subTest(code=code):
                found = subprocess.run([sys.executable, str(REPO / "webapp/deploy/timeline_check.py"), "found",
                                        "--timeline-id", written, "--request-id", rid],
                                       input="\n".join(self.log()), capture_output=True, text=True)
                self.assertEqual(found.returncode, code, found.stdout)


def check_service_free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class VerifyMarksItsRequests(unittest.TestCase):
    """Every request --verify sends through the domain carries the probe marker (OPS-3 D14), so the reading script
    leaves it out; and verify checks its timeline."""

    SCRIPT = (REPO / "scripts" / "deploy_webapp.sh").read_text()
    # From the marker on: public_page, which verify and the preflight's probe (OPS-34) fetch the page with, then verify.
    VERIFY = SCRIPT[SCRIPT.index("PROBE=(-H"):SCRIPT.index("on_verify_failure() {")]

    def test_every_curl_through_the_domain_carries_the_marker(self):
        commands = self.VERIFY.replace("\\\n", " ").splitlines()   # a command continued over lines is one
        public = [ln for ln in commands if "curl " in ln and "$PUBLIC_URL" in ln]
        self.assertGreaterEqual(len(public), 4)
        for line in public:
            with self.subTest(line=line.strip()[:60]):
                self.assertIn('"${PROBE[@]}"', line)
        self.assertIn('PROBE=(-H "X-Coffee-CV-Probe: verify")', self.SCRIPT)

    def test_verify_posts_its_timeline_and_reads_the_fronts_log(self):
        self.assertIn('timeline_check.py" post', self.VERIFY)
        self.assertIn('timeline_check.py" found', self.VERIFY)
        self.assertIn("$FRONT_LOG_DIR/requests.jsonl", self.VERIFY)
        self.assertIn("FRONT_LOG_DIR=${FRONT_LOG_DIR:-" + check_service.DEFAULT_LOG_DIR + "}", self.SCRIPT)


class VerifySendsTheFrontsVersion(unittest.TestCase):
    """verify's own lines for the timeline, run in bash with timeline_check.py stood in for: the timeline goes at the
    schema version the front's release takes, which the release's own schema says (4 since OPS-30 D11, 3 with the
    queue, OPS-8 D19, 2 before it). The rollback of c38f9de's release to 7afc5f3 failed verify with a 400 for a
    version-3 timeline (OPS-8 plan P7)."""

    SCRIPT = VerifyMarksItsRequests.SCRIPT
    KV = re.search(r"^kv\(\) \{.*\}$", SCRIPT, re.M)[0]
    TIMELINE = SCRIPT[SCRIPT.index("      # Its timeline (ticket OPS-3 D14)"):
                      SCRIPT.index("      # The queue (ticket OPS-8 D28)")]

    def sent(self, front: str) -> str:
        """What verify gave timeline_check.py post, the front saying `front`."""
        return re.search(r"^   ran (.*)$", self.verify(front), re.M)[1]

    def verify(self, front: str) -> str:
        """verify's lines for the timeline, the front saying `front`, ending with its count of failures."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "timeline_check.py").write_text(
                "import sys\nif sys.argv[1] == 'post':\n    print('ran', *sys.argv[1:])\n    sys.exit(1)\n")
            script = "\n".join(["note() { printf '   %s\\n' \"$*\"; }", self.KV, "verify() {", "  local fails=0",
                                self.TIMELINE, '  echo "fails=$fails"', "}", "verify"])
            run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={
                "PATH": "/usr/bin:/bin", "front": front, "LOCAL_PY": sys.executable, "DEPLOY_DIR": tmp,
                "PUBLIC_URL": "https://example.invalid", "rid": RID})
        return run.stdout

    def test_a_front_whose_version_cannot_be_read_fails_unsent(self):   # review: never `--version ""`
        said = self.verify("TIMELINES=1\nQUEUE=1\nTIMELINE_VERSION=")
        self.assertNotIn("ran ", said)
        self.assertIn("FAIL  the front's release takes timelines, but no VERSION was read from its "
                      "coffeecv/timeline_schema.py", said)
        self.assertIn("fails=1", said)

    def test_each_front_takes_the_version_its_release_says(self):   # OPS-30 D11: 4 since OPS-30, 3 with OPS-8
        for version in timeline_schema.READ_VERSIONS:
            with self.subTest(version=version):
                self.assertEqual(self.sent(f"TIMELINES=1\nQUEUE=1\nTIMELINE_VERSION={version}"),
                                 f"post --url https://example.invalid --request-id {RID} --version {version}")

    def test_the_front_says_the_version_its_release_takes(self):
        """The front's state reads the release's own schema (every release with timelines has its VERSION line), so a
        rollback to a release before OPS-30 is sent the version it takes, not the deploying tree's."""
        line = next(ln for ln in self.SCRIPT.splitlines() if 'echo "TIMELINE_VERSION=' in ln)
        for schema, want in (("VERSION = 3\nREAD_VERSIONS = (1, 2, 3)\n", "3"),
                             ((REPO / "coffeecv" / "timeline_schema.py").read_text(), str(timeline_schema.VERSION))):
            with self.subTest(want=want), tempfile.TemporaryDirectory() as cur:
                (Path(cur) / "coffeecv").mkdir()
                (Path(cur) / "coffeecv" / "timeline_schema.py").write_text(schema)
                run = subprocess.run(["bash", "-c", line], capture_output=True, text=True, check=True,
                                     env={"PATH": "/usr/bin:/bin", "cur": cur})
                self.assertEqual(run.stdout, f"TIMELINE_VERSION={want}\n")


if __name__ == "__main__":
    unittest.main()
