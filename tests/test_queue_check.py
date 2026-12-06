"""--verify's check of the queue (ticket OPS-8 D28, plan P6), through the domain. Plain unittest.

    python -m unittest tests.test_queue_check

webapp/deploy/queue_check.py sends two photos at once and holds the second to a progress line "queued, ahead 1" and
then its answer, and reads GET /queue as a page on another site would. Here the domain is the front's rendered nginx
site with the real check service and a fake inference host behind it (tests/test_front_site.py's rig), reached as a
browser reaches the domain; without nginx those tests skip. What a pair of answers comes to is checked on its own, and
the deploy script's wiring as text.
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
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
sys.path.insert(0, str(REPO / "webapp" / "front"))
import check_service  # noqa: E402
import queue_check  # noqa: E402

from tests._tiers import real_data  # noqa: E402
from tests.test_front_check_service import JPEG, FakeInferenceHost, log_lines  # noqa: E402
from tests.test_front_site import DOMAIN, FrontRig, Visit  # noqa: E402

TOP1 = "kenya"


def answer(*parts: dict) -> str:
    return "".join(json.dumps(p) + "\n" for p in parts)


def progress(stage: str, ahead: int | None = None) -> dict:
    return {"part": "progress", "stage": stage, **({"ahead": ahead} if ahead is not None else {}), "eta_s": 5}


PREVIEW, SEGMENTATION = {"part": "preview"}, {"part": "segmentation"}
CLASSIFIED = {"part": "classification", "verdict": "accepted", "ranked": [{"id": TOP1, "p": 0.9}]}


class TheSecondsWait(unittest.TestCase):
    """What two answers sent at once come to: the photo that waited, and what it was told while it waited."""

    def test_the_photo_that_waited_behind_the_other(self):
        first = answer(PREVIEW, progress("crossing"), SEGMENTATION, CLASSIFIED)
        second = answer(PREVIEW, progress("queued", 1), progress("crossing"), SEGMENTATION, CLASSIFIED)
        self.assertEqual(queue_check.waited([first, second]), "queued, ahead 1")
        self.assertEqual(queue_check.waited([second, first]), "queued, ahead 1")   # whichever the front took first

    def test_photos_ahead_of_both_counted_down_to_the_other(self):   # a visitor's photo there too: 2, then 1
        second = answer(PREVIEW, progress("queued", 2), progress("queued", 1), CLASSIFIED)
        self.assertEqual(queue_check.waited([answer(PREVIEW, CLASSIFIED), second]), "queued, ahead 1")

    def test_neither_waited(self):
        both = answer(PREVIEW, progress("classifying"), CLASSIFIED)
        self.assertEqual(queue_check.waited([both, both]), "neither photo was queued")

    def test_a_wait_never_told_one_ahead(self):
        second = answer(PREVIEW, progress("queued", 2), CLASSIFIED)
        self.assertEqual(queue_check.waited([answer(PREVIEW, CLASSIFIED), second]), "queued, ahead 2")

    def test_a_release_without_progress_lines(self):   # the parts it cannot parse are not its business
        self.assertEqual(queue_check.waited([answer(PREVIEW, CLASSIFIED), "not json\n"]), "neither photo was queued")

    def test_lines_that_are_not_json_objects_are_passed_over(self):
        second = "not json\n[1]\n\n" + answer(PREVIEW, progress("queued", 1), CLASSIFIED) + '"queued"\n7\n'
        self.assertEqual(queue_check.waited([answer(PREVIEW, CLASSIFIED), second]), "queued, ahead 1")
        self.assertEqual(queue_check.top1(second), TOP1)
        self.assertEqual(queue_check.top1('{"part": "error", "message": "busy"}\n'), "error: busy")
        self.assertEqual(queue_check.top1("not json\n[]\n"), "-")


class RigHandler(urllib.request.HTTPSHandler):
    """https://DOMAIN/ reaches the rig's stream port, as the proxy's does the domain, trusting the rig's certificate."""

    def __init__(self, port: int, ca: Path):
        super().__init__()
        self.port, self.ca = port, ca

    def https_open(self, req):
        return self.do_open(lambda host, **kw: Visit(self.port, self.ca), req)


@real_data   # several seconds: nginx, the check service and the fake host's answers, a second apart
class ThroughTheFront(FrontRig):
    def setUp(self):
        super().setUp()
        FakeInferenceHost.gap_s = 2.0   # the first photo still at the host when the second's preview is out
        self.addCleanup(setattr, FakeInferenceHost, "classification", FakeInferenceHost.classification)
        FakeInferenceHost.classification = json.dumps(CLASSIFIED).encode() + b"\n"
        self.photo = Path(tempfile.mkdtemp(prefix="queue-check-")) / "beans.jpg"
        self.addCleanup(shutil.rmtree, self.photo.parent, ignore_errors=True)
        self.photo.write_bytes(JPEG)
        self.opener = urllib.request.build_opener(RigHandler(self.stream_port, self.tmp / "cert.pem"))

    def run_check(self, top1: str = TOP1) -> tuple[int, list[str]]:
        said = []
        return queue_check.check(f"https://{DOMAIN}", self.photo, top1, said.append, self.opener), said

    def test_two_at_once_the_second_waits_then_is_answered(self):
        rc, said = self.run_check()
        self.assertEqual(rc, 0, "\n".join(said))
        self.assertIn("ok    public /analyze, two at once: the second's progress: queued, ahead 1", said)
        self.assertIn(f"ok    public /analyze, two at once: the first's top-1: {TOP1}", said)
        self.assertIn(f"ok    public /analyze, two at once: the second's top-1: {TOP1}", said)
        self.assertEqual(len(FakeInferenceHost.seen), 2)

    def test_the_queue_is_read_with_its_four_keys_from_another_origin(self):
        rc, said = self.run_check()
        self.assertEqual(rc, 0, "\n".join(said))
        self.assertIn("ok    public GET /queue: 200", said)
        self.assertIn("ok    public GET /queue: its keys: ahead, eta_s, free, retry_s", said)
        self.assertIn("ok        its Access-Control-Allow-Origin: *", said)
        self.assertIn("ok        its Access-Control-Expose-Headers: X-Request-Id, Retry-After", said)

    def test_every_request_is_marked_as_the_deploys(self):   # OPS-3 D14: the reading script leaves them out
        self.run_check()
        posted = [ln for ln in log_lines(self.service_logs) if ln.get("kind") == "request"][-2:]
        self.assertEqual([ln.get("probe") for ln in posted], ["verify", "verify"])

    def test_a_wrong_top1_fails(self):
        rc, said = self.run_check("ethiopia")
        self.assertEqual(rc, 1)
        self.assertIn(f"FAIL  public /analyze, two at once: the second's top-1: got '{TOP1}', want 'ethiopia'", said)


class WithoutTheFrontsNginx(unittest.TestCase):
    """The check service alone answers GET /queue, but sets no CORS header: a domain that serves it so fails."""

    @classmethod
    def setUpClass(cls):
        cls.log_dir = Path(tempfile.mkdtemp(prefix="queue-check-"))
        cls.addClassCleanup(shutil.rmtree, cls.log_dir, ignore_errors=True)
        cls.inference = ThreadingHTTPServer(("127.0.0.1", 0), FakeInferenceHost)
        threading.Thread(target=cls.inference.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.inference.server_close)
        cls.addClassCleanup(cls.inference.shutdown)
        cls.front = check_service.make_server(("127.0.0.1", 0),
                                              f"http://127.0.0.1:{cls.inference.server_address[1]}", cls.log_dir)
        threading.Thread(target=cls.front.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.front.server_close)
        cls.addClassCleanup(cls.front.shutdown)
        cls.url = f"http://127.0.0.1:{cls.front.server_address[1]}"

    def test_the_queue_read_without_cors_fails(self):
        said = []
        self.assertFalse(queue_check.queue_status(self.url, said.append))
        self.assertIn("ok    public GET /queue: its keys: ahead, eta_s, free, retry_s", said)
        self.assertIn("FAIL      its Access-Control-Allow-Origin: got '-', want '*'", said)

    def test_the_command_line(self):
        out = subprocess.run([sys.executable, "-I", str(REPO / "webapp/deploy/queue_check.py"), "--url", self.url,
                              "--photo", str(REPO / "README.md"), "--top1", TOP1], capture_output=True, text=True)
        self.assertEqual(out.returncode, 1, out.stderr)
        self.assertIn("FAIL      its Access-Control-Allow-Origin: got '-', want '*'", out.stdout)


class VerifyChecksTheQueue(unittest.TestCase):
    """--verify runs the check on a front release that has the queue, and only notes one from before OPS-8 (D28)."""

    SCRIPT = (REPO / "scripts" / "deploy_webapp.sh").read_text()
    VERIFY = SCRIPT[SCRIPT.index("verify() {   # returns"):SCRIPT.index("on_verify_failure() {")]

    def test_the_front_says_whether_its_release_has_the_queue(self):
        self.assertIn('echo "QUEUE=$([[ -f "$cur/webapp/front/photo_queue.py" ]] && echo 1)"', self.VERIFY)

    def test_a_release_with_the_queue_is_checked_and_one_without_noted(self):
        gate = self.VERIFY.index('if [[ "$(kv QUEUE "$front")" == 1 ]]; then\n        local queue')
        branch = self.VERIFY[gate:self.VERIFY.index("\n      fi", gate)]
        self.assertIn('queue_check.py" --url "$PUBLIC_URL" --photo "$photo" --top1', branch)
        self.assertIn('note "the front\'s release has no queue (from before OPS-8): its checks skipped"', branch)

    def test_the_exposed_headers_are_the_releases_exactly(self):
        self.assertIn('if [[ "$(kv QUEUE "$front")" == 1 ]]; then want="X-Request-Id, Retry-After"; '
                      'else want=X-Request-Id; fi', self.VERIFY)


class VerifyOnEachRelease(unittest.TestCase):
    """verify's own lines for the queue, run in bash with the front's answers given and queue_check.py stood in for:
    a front release with the queue is checked and its failure fails verify; one from before OPS-8 is a note, exposing
    X-Request-Id alone, and no failure (D28, plan P6)."""

    SCRIPT = VerifyChecksTheQueue.SCRIPT
    KV = re.search(r"^kv\(\) \{.*\}$", SCRIPT, re.M)[0]
    CHECK = re.search(r"^  (check\(\) \{.*\})$", SCRIPT, re.M)[1]
    EXPOSE = SCRIPT[SCRIPT.index("      # OPS-8 D12 exposes"):SCRIPT.index('check "    its Access-Control-Expose-Headers"')]
    QUEUE = SCRIPT[SCRIPT.index("      # The queue (ticket OPS-8 D28)"):SCRIPT.index("      # The page's example photos")]

    def verify(self, front: str, expose: str, queue_rc: int = 0) -> tuple[int, str]:
        """verify's failures and lines, the front saying `front` and its POST exposing `expose`."""
        with tempfile.TemporaryDirectory() as tmp:
            stand_in = Path(tmp) / "queue_check.py"
            stand_in.write_text(f"import sys\nprint('ran', *sys.argv[1:])\nprint('FAIL  stand-in' if {queue_rc} else "
                                f"'ok    stand-in')\nsys.exit({queue_rc})\n")
            script = "\n".join([
                "note() { printf '   %s\\n' \"$*\"; }", self.KV,
                "verify() {", "  local fails=0 want", "  " + self.CHECK, self.EXPOSE,
                '      check "    its Access-Control-Expose-Headers" "$expose" "$want"', self.QUEUE,
                '  echo "fails=$fails"', "}", "verify"])
            run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={
                "PATH": "/usr/bin:/bin", "front": front, "expose": expose, "LOCAL_PY": sys.executable,
                "DEPLOY_DIR": tmp, "PUBLIC_URL": f"https://{DOMAIN}", "photo": "smoke.jpg", "top1": TOP1})
        return int(re.search(r"^fails=(\d+)$", run.stdout, re.M)[1]), run.stdout

    def test_a_release_with_the_queue_is_checked(self):
        fails, said = self.verify("CURRENT=r2\nQUEUE=1", "X-Request-Id, Retry-After")
        self.assertEqual(fails, 0, said)
        self.assertIn(f"ran --url https://{DOMAIN} --photo smoke.jpg --top1 {TOP1}", said)
        self.assertIn("ok        its Access-Control-Expose-Headers: X-Request-Id, Retry-After", said)

    def test_its_failed_queue_check_fails_verify(self):
        fails, said = self.verify("QUEUE=1", "X-Request-Id, Retry-After", queue_rc=1)
        self.assertEqual(fails, 1, said)
        self.assertIn("FAIL  stand-in", said)

    def test_a_release_with_the_queue_that_hides_retry_after_fails(self):
        fails, said = self.verify("QUEUE=1", "X-Request-Id")
        self.assertEqual(fails, 1, said)

    def test_a_release_from_before_ops8_is_a_note_not_a_failure(self):
        fails, said = self.verify("CURRENT=r1\nQUEUE=", "X-Request-Id")
        self.assertEqual(fails, 0, said)
        self.assertNotIn("ran ", said)
        self.assertIn("the front's release has no queue (from before OPS-8): its checks skipped", said)
        self.assertIn("ok        its Access-Control-Expose-Headers: X-Request-Id", said)


class VerifyReadsTheProgressLines(unittest.TestCase):
    """verify's own lines for /analyze's parts through the domain, run in bash with the real answer_check.py: since
    OPS-8 (D9) the front sends progress lines before the host's lines, to a photo with nothing ahead too (crossing,
    then classifying), each with its stage and eta_s and, while queued only, ahead; a front from before OPS-8 sends
    none. Since OPS-30 (D3, D8) they start at admission and the preview goes out among them when it is made; before
    OPS-30 the preview came first. The release of c38f9de failed on these (OPS-8 plan P7)."""

    SCRIPT = VerifyChecksTheQueue.SCRIPT
    PARTS = SCRIPT[SCRIPT.index("      # The lines the staged app gave"):SCRIPT.index("      local top1")]
    HOSTS = json.dumps({"analyze": {"parts": [SEGMENTATION, CLASSIFIED]}})

    def verify(self, queue: str, *parts: dict) -> tuple[int, str]:
        """verify's failures and lines, the front saying QUEUE=`queue` and answering `parts`."""
        with tempfile.TemporaryDirectory() as tmp:
            body = Path(tmp) / "body"
            body.write_text(answer(*parts))
            script = "\n".join([
                "note() { printf '   %s\\n' \"$*\"; }", VerifyOnEachRelease.KV,
                "verify() {", "  local fails=0 want", "  " + VerifyOnEachRelease.CHECK, self.PARTS,
                '  echo "fails=$fails"', "}", "verify"])
            run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={
                "PATH": "/usr/bin:/bin", "front": f"CURRENT=r\nQUEUE={queue}", "body": str(body),
                "public_expected": self.HOSTS, "LOCAL_PY": sys.executable, "DEPLOY_DIR": str(REPO / "webapp/deploy")})
        return int(re.search(r"^fails=(\d+)$", run.stdout, re.M)[1]), run.stdout

    def test_a_photo_with_nothing_ahead_told_crossing_then_classifying(self):   # the live log's answer
        fails, said = self.verify("1", PREVIEW, progress("crossing"), progress("classifying"), SEGMENTATION, CLASSIFIED)
        self.assertEqual(fails, 0, said)
        self.assertNotIn("FAIL", said)

    def test_a_photo_that_waited(self):
        fails, said = self.verify("1", PREVIEW, progress("queued", 2), progress("queued", 1), progress("crossing"),
                                  progress("crossing"), progress("classifying"), SEGMENTATION, CLASSIFIED)
        self.assertEqual(fails, 0, said)

    def test_a_front_from_before_ops8_sends_none(self):
        fails, said = self.verify("", PREVIEW, SEGMENTATION, CLASSIFIED)
        self.assertEqual(fails, 0, said)
        self.assertIn("ok    public /analyze parts: preview, segmentation, classification", said)

    def test_progress_from_a_front_from_before_ops8_fails(self):
        fails, said = self.verify("", PREVIEW, progress("crossing"), SEGMENTATION, CLASSIFIED)
        self.assertGreaterEqual(fails, 1, said)

    def test_the_preview_goes_out_among_the_progress_lines(self):   # OPS-30 D8: when made, after the lines before it
        for parts in ((PREVIEW, progress("crossing"), progress("classifying")),   # a front from before OPS-30
                      (progress("waiting_to_canonicalize", 0), progress("canonicalizing"), PREVIEW,
                       progress("crossing"), progress("classifying")),
                      (progress("canonicalizing"), progress("queued", 1), PREVIEW, progress("crossing")),
                      (progress("canonicalizing"), progress("crossing"), progress("classifying"), PREVIEW)):
            with self.subTest(parts=[p.get("stage", p["part"]) for p in parts]):
                fails, said = self.verify("1", *parts, SEGMENTATION, CLASSIFIED)
                self.assertEqual(fails, 0, said)

    def test_the_hosts_lines_still_required_in_order_after_the_preview_and_progress(self):
        for parts in ((PREVIEW, progress("crossing"), CLASSIFIED, SEGMENTATION),
                      (PREVIEW, progress("crossing"), SEGMENTATION),
                      (progress("canonicalizing"), progress("crossing"), SEGMENTATION, CLASSIFIED),   # no preview
                      (progress("canonicalizing"), progress("crossing"), SEGMENTATION, PREVIEW, CLASSIFIED),
                      (progress("canonicalizing"), PREVIEW, progress("crossing"), PREVIEW, SEGMENTATION, CLASSIFIED),
                      (PREVIEW, SEGMENTATION, progress("classifying"), CLASSIFIED)):
            with self.subTest(parts=[p.get("stage", p["part"]) for p in parts]):
                fails, said = self.verify("1", *parts)
                self.assertGreaterEqual(fails, 1, said)
                self.assertIn("FAIL  public /analyze parts", said)

    def test_a_front_with_the_queue_that_sends_no_progress_fails(self):   # D9: from crossing, to every photo
        fails, said = self.verify("1", PREVIEW, SEGMENTATION, CLASSIFIED)
        self.assertGreaterEqual(fails, 1, said)

    def test_a_malformed_progress_line_fails(self):
        bad = {"no eta_s": {"part": "progress", "stage": "crossing"},
               "eta_s 0": {**progress("crossing"), "eta_s": 0},
               "eta_s not whole": {**progress("crossing"), "eta_s": 2.5},
               "eta_s true": {**progress("crossing"), "eta_s": True},
               "an unknown stage": {**progress("crossing"), "stage": "waiting"},
               "ahead while crossing": progress("crossing", 1),
               "queued without ahead": progress("queued"),
               "ahead 0": progress("queued", 0),
               "an unknown key": {**progress("crossing"), "note": "x"}}
        for why, line in bad.items():
            with self.subTest(why):
                fails, said = self.verify("1", PREVIEW, line, progress("classifying"), SEGMENTATION, CLASSIFIED)
                self.assertGreaterEqual(fails, 1, said)

    def test_the_stages_before_the_queue_are_read(self):   # OPS-30 D7: waiting for the canonicalizer, then its turn
        for lines in ((progress("waiting_to_canonicalize", 2), progress("waiting_to_canonicalize", 0),
                       progress("canonicalizing")),
                      (progress("canonicalizing"),)):
            with self.subTest(lines=[ln["stage"] for ln in lines]):
                fails, said = self.verify("1", *lines, PREVIEW, progress("crossing"), progress("classifying"),
                                          SEGMENTATION, CLASSIFIED)
                self.assertEqual(fails, 0, said)
        for why, line in {"waiting without ahead": progress("waiting_to_canonicalize"),
                          "waiting with ahead -1": progress("waiting_to_canonicalize", -1),
                          "ahead while canonicalizing": progress("canonicalizing", 1)}.items():
            with self.subTest(why):
                fails, said = self.verify("1", line, PREVIEW, progress("crossing"), SEGMENTATION, CLASSIFIED)
                self.assertGreaterEqual(fails, 1, said)

    def test_stages_out_of_order_fail(self):
        fails, said = self.verify("1", PREVIEW, progress("classifying"), progress("crossing"), SEGMENTATION,
                                  CLASSIFIED)
        self.assertGreaterEqual(fails, 1, said)


class VerifyReadsTheTop1(unittest.TestCase):
    """verify's own line for the public answer's top-1, run in bash with the real answer_check.py: the answer's last
    part read through the answer-parts module (OPS-33 D4), held to the staged app's expected answer, which jq still
    reads, since the probe writes that answer's JSON."""

    SCRIPT = VerifyChecksTheQueue.SCRIPT
    TOP1 = SCRIPT[SCRIPT.index("      local top1"):SCRIPT.index("      if (( fronts_preview )); then")]

    def verify(self, expected: list[dict], *parts: dict) -> tuple[int, str]:
        """verify's failures and lines, the staged app answering `expected` and the front `parts`."""
        with tempfile.TemporaryDirectory() as tmp:
            body = Path(tmp) / "body"
            body.write_text(answer(*parts))
            script = "\n".join([
                "note() { printf '   %s\\n' \"$*\"; }", "verify() {", "  local fails=0",
                "  " + VerifyOnEachRelease.CHECK, self.TOP1,
                '  echo "fails=$fails"', "}", "verify"])
            run = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={
                "PATH": "/usr/bin:/bin", "body": str(body), "public_expected": json.dumps({"analyze": {"parts": expected}}),
                "LOCAL_PY": sys.executable, "DEPLOY_DIR": str(REPO / "webapp/deploy")})
        return int(re.search(r"^fails=(\d+)$", run.stdout, re.M)[1]), run.stdout

    def test_the_same_top1_passes(self):
        fails, said = self.verify([SEGMENTATION, CLASSIFIED], PREVIEW, progress("crossing"), SEGMENTATION, CLASSIFIED)
        self.assertEqual(fails, 0, said)
        self.assertIn(f"ok    public /analyze top-1: {TOP1}", said)

    def test_a_refusal_is_none_on_both_sides(self):
        refused = {"part": "classification", "verdict": "refused_ood", "ranked": []}
        fails, said = self.verify([SEGMENTATION, refused], PREVIEW, SEGMENTATION, refused)
        self.assertEqual(fails, 0, said)
        self.assertIn("ok    public /analyze top-1: -", said)

    def test_an_answer_that_ended_in_an_error_fails(self):
        fails, said = self.verify([SEGMENTATION, CLASSIFIED], PREVIEW, {"part": "error", "outcome": "busy"})
        self.assertEqual(fails, 1, said)
        self.assertIn(f"FAIL  public /analyze top-1: got '-', want '{TOP1}'", said)

    def test_the_public_answer_is_read_by_the_module_not_jq(self):
        self.assertIn('"$LOCAL_PY" "$DEPLOY_DIR/answer_check.py" top1 "$body"', self.TOP1)
        self.assertNotIn("jq -rs", self.TOP1)


if __name__ == "__main__":
    unittest.main()
