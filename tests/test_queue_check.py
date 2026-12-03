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


if __name__ == "__main__":
    unittest.main()
