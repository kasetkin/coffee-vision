"""The front's check service (ticket OPS-15 P1), between a client and a fake inference host. Plain unittest.

    python -m unittest tests.test_front_check_service

webapp/front/check_service.py takes POST /analyze from the front's nginx, refuses what must not cross the tunnel
(over 40 MB, ML-19 D23; not an image, D2), opens its own answer's stream once the photo is admitted (OPS-30 D3),
canonicalizes the photo (ticket ML-19 P9; since OPS-22, with the front's own settings and every upload, a canonical one
included; since OPS-30 D6, one over the pixel ceiling or that cannot be read is an error line, refused), sends the
preview made
from that canonical photo while it forwards the form with the canonical photo in place of the visitor's to the
inference host, and relays the host's lines after it (ADR 0023, ADR 0043; ML-37 D15, D16, D23, D24, D26); an inference
host it cannot reach, or one that refuses, is an error line after the preview: offline, busy or failed (D12, ML-37
D26). The service runs in this process on a loopback port, as under systemd; the inference host is a stdlib server
here.
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import base64

import imagecodecs
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "webapp" / "front"))
import check_service  # noqa: E402
import spooled_form  # noqa: E402

from coffeecv import canonical, timeline_schema  # noqa: E402
from tests._tiers import real_data  # noqa: E402
from tests.test_timeline_schema import timeline  # noqa: E402

def _jpeg() -> bytes:
    """A real photo, small: the service decodes and canonicalizes what it forwards. Bytes after its end marker (the
    cap tests pad it) are ignored by the decoder."""
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(buf, "JPEG",
                                                                                                 quality=90)
    return buf.getvalue()


JPEG = _jpeg()


def front(data: bytes, name: str = "") -> bytes:
    """What the front makes of an upload (OPS-22 D1, D3): decoded and encoded with its own settings, whatever it is."""
    return canonical.canonicalize_with(data, name, canonical.FRONT_SETTINGS).canonical
RAW_DNG = "dataset/segmenter_positives/20261027_135613_Pixel_9_Pro_Guatemala.dng"   # 3628 x 2732, 9.9 MP
BOUNDARY = "----coffeeboundary7"
RID = "0123456789abcdef0123456789abcdef"   # a request ID as the front's nginx makes it ($request_id, OPS-3 D8)
OFFLINE_LINE = {"outcome": "offline", "message": "the classifier is offline"}   # ML-37 D26's error line, less its part


def forwarded_photo(body: bytes) -> tuple[str, bytes]:
    """The filename and bytes of the photo part of a form the service forwarded."""
    span = spooled_form.photo_span(f"multipart/form-data; boundary={BOUNDARY}", body)
    return span.filename, body[span.start:span.end]


def form(filename: str | None, data: bytes, skip_crop: bool = False) -> bytes:
    """A multipart/form-data body as a browser sends it: the photo part, and skip_crop when set."""
    parts = []
    if filename is not None:
        parts.append(f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="photo"; filename="{filename}"\r\n'
                     f"Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
    if skip_crop:
        parts.append(f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="skip_crop"\r\n\r\n1\r\n'.encode())
    return b"".join(parts) + f"--{BOUNDARY}--\r\n".encode()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeInferenceHost(BaseHTTPRequestHandler):
    """yappy's side: records each request, then answers as `reply` says."""

    seen: list[dict] = []
    # stream: two lines a second apart; cut: the first line of a chunked answer, then the connection dropped;
    # garbage: not HTTP; or an int, a plain status with a JSON body
    reply = "stream"
    release = threading.Event()   # set: answer at once; cleared: hold the answer until it is set
    extra_headers: dict[str, str] = {}   # sent with every status or stream answer as well (tests/test_front_site.py)
    # The app answers under the ID it was sent (OPS-3 D8); off, an answer with none, as yappy's nginx's own busy 503.
    echo_id = True
    gap_s = 1.0   # between a streamed answer's two lines
    classification = b'{"part": "classification"}\n'   # a streamed answer's last line (tests/test_queue_check.py ranks)

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        FakeInferenceHost.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        FakeInferenceHost.release.wait(10)
        if FakeInferenceHost.reply == "garbage":
            self.wfile.write(b"this is not an HTTP answer\r\n\r\n")
            return
        if FakeInferenceHost.reply == "cut":
            self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n"
                             b'19\r\n{"part": "segmentation"}\n\r\n')
            self.wfile.flush()
            self.close_connection = True
            return
        if FakeInferenceHost.reply != "stream":
            payload = json.dumps({"error": f"inference host says {FakeInferenceHost.reply}"}).encode()
            self.send_response(FakeInferenceHost.reply)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_id()
            self.send_extra_headers()
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Accel-Buffering", "no")
        self.send_id()
        self.send_extra_headers()
        self.end_headers()
        self.wfile.write(SEGMENTATION)
        self.wfile.flush()
        time.sleep(FakeInferenceHost.gap_s)
        self.wfile.write(FakeInferenceHost.classification)

    def send_id(self):
        if FakeInferenceHost.echo_id and "X-Request-Id" in self.headers:
            self.send_header("X-Request-Id", self.headers["X-Request-Id"])

    def send_extra_headers(self):
        for k, v in FakeInferenceHost.extra_headers.items():
            self.send_header(k, v)

    def log_message(self, *args):
        pass


FakeInferenceHost.release.set()   # answering at once unless a test holds it (tests/test_front_site.py uses it too)
SEGMENTATION = b'{"part": "segmentation"}\n'   # the fake host's first line (ML-37 D24)


def lines(resp, progress: bool = False) -> list[dict]:
    """An answer's lines (ADR 0023), each one JSON object, read to its end; its progress lines (OPS-8 D9) left out
    unless asked for: tests/test_front_queue.py tests them, and how many come depends on timing."""
    got = [json.loads(ln) for ln in resp.read().splitlines()]
    return got if progress else [ln for ln in got if ln["part"] != "progress"]


@contextlib.contextmanager
def full_queue(server):
    """Every place in the service's queue taken, as by photos waiting (OPS-8 D6), until the block ends."""
    queue = server.RequestHandlerClass.queue
    taken = []
    while (ticket := queue.admit()) is not None:
        taken.append(ticket)
    try:
        yield
    finally:
        for ticket in taken:
            queue.done(ticket)


def next_line(resp) -> bytes:
    """The answer's next line as sent, past any progress line (OPS-8 D9)."""
    while (line := resp.readline()).startswith(b'{"part": "progress"'):
        pass
    return line


def preview_of(photo: bytes) -> bytes:
    """The preview of a canonical photo as the host would read it (ML-37 D4, D15): its model picture
    (canonical.load_canonical, the host's one read), its long side at most 1024 px by Pillow's thumbnail, JPEG q85,
    untagged. Written out here, not imported: the front's own code must give these bytes."""
    thumb = Image.fromarray(canonical.load_canonical(photo))
    thumb.thumbnail((1024, 1024))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def log_lines(log_dir: Path) -> list[dict]:
    """The check service's log, one JSON object per line (OPS-3 P2): the whole lines only, since the service may be
    writing the next one as this reads."""
    path = log_dir / check_service.LOG_FILE
    return [json.loads(ln) for ln in path.read_text().split("\n")[:-1]] if path.exists() else []


def log_line(log_dir: Path, rid: str) -> dict:
    """The check service's one line for request `rid`, once written: it is written after the answer has gone out."""
    for _ in range(100):
        found = [ln for ln in log_lines(log_dir) if ln.get("request_id") == rid]
        if found:
            [line] = found
            return line
        time.sleep(0.02)
    raise AssertionError(f"no log line for {rid}")


class CheckService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log_dir = Path(tempfile.mkdtemp(prefix="check-service-log-"))
        cls.addClassCleanup(shutil.rmtree, cls.log_dir, ignore_errors=True)
        cls.inference = ThreadingHTTPServer(("127.0.0.1", 0), FakeInferenceHost)
        threading.Thread(target=cls.inference.serve_forever, daemon=True).start()
        cls.service = cls.serve(f"http://127.0.0.1:{cls.inference.server_address[1]}")

    @classmethod
    def serve(cls, inference_url: str):
        server = check_service.make_server(("127.0.0.1", 0), inference_url, cls.log_dir)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        return server

    @classmethod
    def tearDownClass(cls):
        cls.inference.shutdown()
        cls.inference.server_close()

    def setUp(self):
        FakeInferenceHost.seen.clear()
        FakeInferenceHost.reply = "stream"
        FakeInferenceHost.release.set()
        FakeInferenceHost.echo_id = True
        FakeInferenceHost.gap_s = 1.0

    def post(self, body: bytes, server=None, headers: dict | None = None, path: str = "/analyze"):
        """Opens the request, with a fresh request ID unless `headers` names one; the caller reads the response.
        Returns (connection, response)."""
        server = server or self.service
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.request("POST", path, body=body, headers={
            "Content-Type": f"multipart/form-data; boundary={BOUNDARY}", "X-Request-Id": uuid.uuid4().hex,
            **(headers or {})})
        self.addCleanup(conn.close)
        return conn, conn.getresponse()

    @real_data   # about 1.5 s: the fake answer's lines are a second apart
    def test_a_photo_crosses_canonicalized_and_its_answer_streams_back(self):
        body = form("beans.jpg", JPEG, skip_crop=True)
        _, resp = self.post(body, headers={"Accept-Language": "pt-BR", "User-Agent": "Mozilla/5.0 (Android)"})
        preview = json.loads(next_line(resp))
        first = next_line(resp)
        t_first = time.monotonic()
        second = next_line(resp)
        waited = time.monotonic() - t_first
        self.assertEqual(resp.status, 200)
        self.assertEqual(set(preview), {"part", "jpeg"})   # ML-37 D24
        self.assertEqual(preview["part"], "preview")
        self.assertEqual((first, second), (SEGMENTATION, b'{"part": "classification"}\n'))
        self.assertGreater(waited, 0.5, "the segmentation was held back until the classification: the answer was "
                                        "buffered")
        self.assertEqual(resp.getheader("Content-Type"), "application/x-ndjson")
        self.assertEqual(resp.getheader("X-Accel-Buffering"), "no", "the front's nginx would buffer the answer")
        [seen] = FakeInferenceHost.seen
        self.assertEqual(resp.getheader("X-Request-Id"), seen["headers"]["X-Request-Id"])
        self.assertEqual(seen["path"], "/analyze")
        name, photo = forwarded_photo(seen["body"])
        self.assertEqual(name, "beans.jxl")
        self.assertTrue(canonical.is_canonical(photo))
        self.assertEqual(photo, front(JPEG, "beans.jpg"))   # the visitor's photo never crosses
        self.assertIn(b'name="skip_crop"\r\n\r\n1\r\n', seen["body"])     # every other field as sent
        self.assertEqual(seen["headers"]["Content-Type"], f"multipart/form-data; boundary={BOUNDARY}")
        self.assertEqual(seen["headers"]["Accept-Language"], "pt-BR")
        self.assertEqual(seen["headers"]["User-Agent"], "Mozilla/5.0 (Android)")

    def test_the_preview_is_the_model_picture_of_the_photo_that_crossed(self):   # ML-37 D4, D15
        big = np.random.default_rng(2).integers(0, 255, (1100, 1500, 3), dtype=np.uint8)   # shrunk to 1024 x 751
        for name, data in (("beans.jpg", JPEG), ("big.png", imagecodecs.png_encode(big))):
            with self.subTest(name):
                FakeInferenceHost.seen.clear()
                _, resp = self.post(form(name, data))
                preview = lines(resp)[0]
                photo = forwarded_photo(FakeInferenceHost.seen[0]["body"])[1]
                jpeg = base64.b64decode(preview["jpeg"])
                self.assertEqual(jpeg, preview_of(photo), "not the host's model picture, byte for byte")
                self.assertLessEqual(max(Image.open(io.BytesIO(jpeg)).size), 1024)

    def test_the_preview_goes_out_before_the_photo_has_been_answered(self):   # ML-37 D15
        FakeInferenceHost.release.clear()
        self.addCleanup(FakeInferenceHost.release.set)
        _, resp = self.post(form("beans.jpg", JPEG))
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "application/x-ndjson")
        self.assertEqual(resp.getheader("X-Accel-Buffering"), "no", "the front's nginx would buffer the answer")
        self.assertEqual(json.loads(next_line(resp))["part"], "preview")
        self.assertEqual(len(FakeInferenceHost.seen), 1, "the host has the photo and has not answered")
        FakeInferenceHost.release.set()
        self.assertEqual([ln["part"] for ln in lines(resp)], ["segmentation", "classification"])

    def test_a_preview_the_front_cannot_make_is_left_out(self):   # ML-37 D23
        with mock.patch.object(check_service.preview, "from_canonical", side_effect=MemoryError("no room")):
            _, resp = self.post(form("beans.jpg", JPEG))
            self.assertEqual(resp.status, 200)
            self.assertEqual([ln["part"] for ln in lines(resp)], ["segmentation", "classification"])
        line = self.line(resp)
        self.assertEqual((line["status"], line["outcome"], line["preview_error"]),
                         (200, "relayed", "MemoryError: no room"))
        self.assertNotIn("to_preview_ms", line)
        self.assertNotIn("preview_build_ms", line)
        self.assertIsInstance(line["to_segmentation_ms"], int)

    def test_one_requests_three_lines_through_the_reading_script(self):   # ML-37 D27
        """This service's line, as it writes it, beside the host's and the page's for the same photo (in their own
        forms: the app's fields, a timeline at the version the schema takes), read by coffeecv.timelines: an answer, an
        answer with no preview (D23) and a refusal after the preview (D26)."""
        from coffeecv import timelines

        def page(rid: str, outcome: str, **times) -> str:
            t = timeline_schema.check({"v": timeline_schema.VERSION, "request_id": rid, "control": "choose_photo", "outcome": outcome,
                                       "total_ms": 30000, "attempts": [{"request_id": rid, "status": 200,
                                                                        "upload_ms": 900}], **times}, set())
            return json.dumps({"ts": "2026-11-26T12:00:30.000+00:00", "kind": "timeline", "request_id": uuid.uuid4().hex,
                               "timeline": t})

        def host(rid: str) -> str:
            return json.dumps({"ts": "2026-11-26T12:00:20.000+00:00", "level": "INFO", "msg": "request",
                               "request_id": rid, "endpoint": "/analyze", "status": 200, "latency_ms": 5400,
                               "segmentation_ms": 2400, "segmentation_build_ms": 40, "outcome": "complete",
                               "parts_sent": 2, "decode_ms": 300, "crop_detect_ms": 1900, "inference_ms": 2900})

        def through(reply, patch=None):
            FakeInferenceHost.reply = reply
            with patch or contextlib.nullcontext():
                _, resp = self.post(form("beans.jpg", JPEG))
                resp.read()
            return self.line(resp)

        answered = through("stream")
        no_preview = through("stream", mock.patch.object(check_service.preview, "from_canonical", side_effect=OSError("disk")))
        refused = through(503)
        lines_by_id = {
            answered["request_id"]: (host(answered["request_id"]),
                                     page(answered["request_id"], "answered", to_preview_ms=300, preview_drawn_ms=20,
                                          to_segmentation_ms=1400, segmentation_drawn_ms=10, to_answer_ms=2500)),
            no_preview["request_id"]: (host(no_preview["request_id"]),
                                       page(no_preview["request_id"], "answered", to_segmentation_ms=1400,
                                            segmentation_drawn_ms=10, to_answer_ms=2500)),
            refused["request_id"]: (None, page(refused["request_id"], "busy", to_preview_ms=300, preview_drawn_ms=20)),
        }
        report = timelines.build({"front_access": [], "inference_access": [],
                                  "service": [json.dumps(s) for s in (answered, no_preview, refused)]
                                  + [p for _, p in lines_by_id.values()],
                                  "app": [h for h, _ in lines_by_id.values() if h]}, "coffee.test")
        steps = {p.request_id: {key: measure(p) for key, _, measure in timelines.STEPS} for p in report.photos}
        outcomes = {p.request_id: p.outcome for p in report.photos}
        self.assertEqual(outcomes, {answered["request_id"]: "answered", no_preview["request_id"]: "answered",
                                    refused["request_id"]: "busy"})
        a, n, r = (steps[x["request_id"]] for x in (answered, no_preview, refused))
        self.assertEqual((a["8p"], a["14"], a["12s"], a["14s"]), (answered["preview_build_ms"], 20, 40, 10))
        self.assertEqual(a["16f"], answered["to_end_ms"] - answered["to_segmentation_ms"])
        self.assertEqual((n["8p"], n["14"], n["14s"]), (None, None, 10))
        self.assertEqual((r["8p"], r["14"], r["14s"], r["16f"]), (refused["preview_build_ms"], 20, None, None))
        self.assertEqual(report.failures, {"page": {"busy": 1}, "front": {"preview_not_made": 1, "busy": 1}})

    def test_the_forwarded_name_cannot_break_the_part_header(self):
        body = form("beans.jpg", JPEG).replace(b'filename="beans.jpg"', b"filename*=utf-8''a%22b%0D%0AX-Evil%3A%201.jpg")
        _, resp = self.post(body)
        resp.read()
        self.assertEqual(resp.status, 200)
        name, photo = forwarded_photo(FakeInferenceHost.seen[0]["body"])
        self.assertEqual(name, "a_b__X-Evil__1.jxl")
        self.assertTrue(canonical.is_canonical(photo))

    def test_a_canonical_upload_is_re_encoded_with_the_fronts_settings(self):   # OPS-22 D3: ML-19 D17's pass-through gone
        canon = canonical.canonicalize(JPEG, "beans.jpg")   # the store's, as each of the page's examples is
        self.assertTrue(canonical.is_canonical(canon))
        _, resp = self.post(form("beans.jxl", canon))
        resp.read()
        self.assertEqual(resp.status, 200)
        name, photo = forwarded_photo(FakeInferenceHost.seen[0]["body"])
        self.assertEqual(name, "beans.jxl")
        self.assertNotEqual(photo, canon)
        self.assertEqual(photo, front(canon, "beans.jxl"))
        self.assertTrue(canonical.is_canonical(photo))
        line = self.line(resp)
        self.assertEqual({k: line.get(k) for k in ("format", "canonical", "canonical_settings", "bits")},
                         {"format": "jxl", "canonical": "canonicalized",
                          "canonical_settings": "front: float e3 q90 18/15 MP", "bits": 16})
        self.assertIsInstance(line["canonicalize_ms"], int)

    @real_data   # about 3 s: an 18 MP photo and one just over, canonicalized
    def test_a_photo_over_18_mp_crosses_at_most_15_mp_and_one_at_18_mp_as_it_is(self):   # OPS-22 D1
        from coffeecv.jxl_header import read_header
        for (w, h), kept in (((6_000, 3_000), True), ((5_443, 3_307), False)):
            with self.subTest(size=(w, h)):
                FakeInferenceHost.seen.clear()
                data = imagecodecs.png_encode(np.full((h, w, 3), 90, np.uint8))
                _, resp = self.post(form("big.png", data))
                resp.read()
                self.assertEqual(resp.status, 200)
                photo = forwarded_photo(FakeInferenceHost.seen[0]["body"])[1]
                self.assertTrue(canonical.is_canonical(photo))
                header = read_header(photo)
                got = (header.width, header.height)
                if kept:
                    self.assertEqual(got, (w, h))
                else:
                    self.assertLessEqual(got[0] * got[1], 15_000_000)
                    self.assertEqual(got, canonical.capped_size(w, h, canonical.FRONT_SETTINGS))
                line = self.line(resp)
                self.assertEqual((line["width"], line["height"]), got)

    def test_a_photo_over_the_pixel_ceiling_never_crosses(self):   # ML-19 D38, D24; OPS-30 D6: an error line
        for name, attr in (("beans.jpg", "MAX_PIXELS"), ("beans.dng", "RAW_MAX_PIXELS")):
            with self.subTest(name=name), mock.patch.object(check_service, attr, 48 * 64 - 1):
                photo = JPEG if name.endswith(".jpg") else b"II*\x00" + JPEG   # a TIFF signature for the .dng
                status, error = self.refused(form(name, photo))
                self.assertEqual((status, error["part"], error["outcome"]), (200, "error", "refused"))
                if name.endswith(".dng"):   # not a real DNG: rawpy cannot read it, so that refusal comes first
                    self.assertTrue(error["message"].startswith("could not read this as an image: "), error)
                    continue
                self.assertEqual(error["message"], "this photo has too many pixels; the limit is 0 MP")
        self.assertEqual(FakeInferenceHost.seen, [])

    def test_a_failure_while_canonicalizing_is_an_answer_not_a_dropped_connection(self):   # OPS-30 D6
        with mock.patch.object(check_service.canonical, "encode", side_effect=MemoryError("no room")):
            self.assertEqual(self.refused(form("beans.jpg", JPEG)),
                             (200, {"part": "error", "outcome": "failed", "message": "could not process this photo"}))
        self.assertEqual(FakeInferenceHost.seen, [])

    def refused(self, body: bytes, **kw) -> tuple[int, dict]:
        """A photo refused once admitted (OPS-30 D6): its status, and its answer's last line, after the progress lines
        and nothing else."""
        _, resp = self.post(body, **kw)
        got = lines(resp)
        self.assertEqual(len(got), 1, f"more than the error line: {got}")
        return resp.status, got[0]

    def test_a_heic_crosses_canonicalized(self):   # ML-19 P9: the iPhone's format
        import pillow_heif
        heif = pillow_heif.from_bytes(mode="RGB", size=(64, 48), data=np.full((48, 64, 3), 90, np.uint8).tobytes())
        buf = io.BytesIO()
        heif.save(buf, quality=90)
        _, resp = self.post(form("IMG_0001.HEIC", buf.getvalue()))
        resp.read()
        self.assertEqual(resp.status, 200)
        name, photo = forwarded_photo(FakeInferenceHost.seen[0]["body"])
        self.assertEqual(name, "IMG_0001.jxl")
        self.assertTrue(canonical.is_canonical(photo))

    @real_data   # a real DNG from the dataset (dvc pull), developed by rawpy
    @unittest.skipUnless((REPO / RAW_DNG).is_file(), "needs the dataset's 9.9 MP DNG")
    def test_a_raw_photo_over_its_own_ceiling_never_crosses(self):   # ML-19 D24
        data = (REPO / RAW_DNG).read_bytes()
        with mock.patch.object(check_service, "MAX_UPLOAD_BYTES", 32 * 2**20), \
                mock.patch.object(check_service, "RAW_MAX_PIXELS", 9_000_000):
            status, error = self.refused(form("photo.dng", data))
        self.assertEqual((status, error["outcome"]), (200, "refused"))
        self.assertIn("camera RAW", error["message"])
        self.assertEqual(FakeInferenceHost.seen, [])

    def test_a_photo_that_cannot_be_decoded_never_crosses(self):   # OPS-30 D6: an error line
        status, error = self.refused(form("beans.jpg", JPEG[:200]))     # a JPEG's signature, cut short
        self.assertEqual((status, error["outcome"]), (200, "refused"))
        self.assertTrue(error["message"].startswith("could not read this as an image: "), error)
        self.assertEqual(FakeInferenceHost.seen, [])

    def answer(self, body: bytes, **kw) -> tuple[int, dict]:
        _, resp = self.post(body, **kw)
        return resp.status, json.loads(resp.read())

    def test_a_file_that_is_not_an_image_never_crosses(self):
        status, payload = self.answer(form("beans.jpg", b"just some text, renamed"))
        self.assertEqual(status, 400)
        self.assertTrue(payload["error"].startswith("could not read this as an image: "), payload)
        self.assertEqual(FakeInferenceHost.seen, [])

    def test_a_request_without_a_photo_is_the_apps_400(self):
        self.assertEqual(self.answer(form(None, b"")), (400, {"error": "no photo uploaded"}))
        self.assertEqual(self.answer(form("", b"")), (400, {"error": "no photo uploaded"}))
        self.assertEqual(FakeInferenceHost.seen, [])

    @real_data   # a few seconds: two 40 MB uploads and one answer
    def test_a_photo_over_the_cap_never_crosses(self):   # ML-19 D23
        cap = check_service.MAX_UPLOAD_BYTES
        self.assertEqual(cap, 40 * 2**20)
        body = form("beans.jpg", JPEG + b"\x00" * cap)
        status, payload = self.answer(body)
        self.assertEqual(status, 413)
        self.assertIn("40 MB", payload["error"])
        self.assertEqual(FakeInferenceHost.seen, [])
        ok = form("beans.jpg", JPEG + b"\x00" * (cap - 4096))
        _, resp = self.post(ok)
        resp.read()
        self.assertEqual(resp.status, 200, "a photo just under the cap is refused")

    def after_the_preview(self, body: bytes, **kw) -> tuple[int, list[str], dict]:
        """An answer whose preview went out first: its status, its lines' names and its last line."""
        _, resp = self.post(body, **kw)
        got = lines(resp)
        return resp.status, [ln["part"] for ln in got], got[-1]

    def test_an_unreachable_inference_host_is_offline(self):   # ML-37 D16, D26: after the preview, a line
        service = self.serve(f"http://127.0.0.1:{free_port()}")   # nothing listens there
        self.assertEqual(self.after_the_preview(form("beans.jpg", JPEG), server=service),
                         (200, ["preview", "error"], {"part": "error", **OFFLINE_LINE}))

    def test_the_inference_hosts_app_down_is_offline(self):
        for down in (502, 504):
            with self.subTest(status=down):
                FakeInferenceHost.reply = down
                self.assertEqual(self.after_the_preview(form("beans.jpg", JPEG)),
                                 (200, ["preview", "error"], {"part": "error", **OFFLINE_LINE}))

    def test_the_error_lines_outcomes_are_the_timelines_words(self):   # ML-37 D26; review S5
        self.assertEqual(set(check_service.MESSAGES),
                         {timeline_schema.OFFLINE, timeline_schema.BUSY, timeline_schema.FAILED})
        self.assertLessEqual(set(check_service.MESSAGES), set(timeline_schema.OUTCOMES))
        self.assertTrue(all(isinstance(m, str) and m for m in check_service.MESSAGES.values()))

    def test_the_inference_hosts_refusals_are_error_lines_after_the_preview(self):   # ML-37 D16, D26
        for status, outcome, message in ((400, "failed", "inference host says 400"),   # the front's photo refused
                                         (503, "busy", check_service.MESSAGES["busy"]),   # its busy backstop (D11)
                                         (500, "failed", "inference host says 500")):   # a failure
            with self.subTest(status=status):
                FakeInferenceHost.reply = status
                _, resp = self.post(form("beans.jpg", JPEG))
                got = lines(resp)
                self.assertEqual((resp.status, [ln["part"] for ln in got]), (200, ["preview", "error"]))
                self.assertEqual(got[1], {"part": "error", "outcome": outcome, "message": message})
                self.assertEqual(resp.getheader("X-Request-Id"), FakeInferenceHost.seen[-1]["headers"]["X-Request-Id"])
                line = self.line(resp)
                self.assertEqual((line["status"], line["upstream_status"], line["outcome"]), (200, status, outcome))

    def test_only_post_analyze_is_served(self):
        self.assertEqual(self.answer(form("beans.jpg", JPEG), path="/classify")[0], 404)
        conn = http.client.HTTPConnection("127.0.0.1", self.service.server_address[1], timeout=10)
        self.addCleanup(conn.close)
        conn.request("GET", "/analyze")
        self.assertEqual(conn.getresponse().status, 405)
        self.assertEqual(FakeInferenceHost.seen, [])


    def line(self, resp) -> dict:
        """The service's log line for the request `resp` answered."""
        return log_line(self.log_dir, resp.getheader("X-Request-Id"))

    def test_a_cut_answer_ends_the_visitors_answer_where_it_was_cut(self):
        FakeInferenceHost.reply = "cut"
        _, resp = self.post(form("beans.jpg", JPEG))
        self.assertEqual(resp.status, 200)
        got = [ln for ln in resp.read().splitlines(keepends=True) if not ln.startswith(b'{"part": "progress"')]
        self.assertEqual(json.loads(got[0])["part"], "preview")
        self.assertEqual(got[1:], [SEGMENTATION])
        line = self.line(resp)
        self.assertEqual((line["status"], line["outcome"], line["relayed_bytes"]), (200, "cut", len(SEGMENTATION)))
        self.assertEqual(line["error"], "IncompleteRead")

    @real_data   # about 1 s: the fake answer's lines are a second apart
    def test_the_log_line_of_a_canonicalized_photo(self):   # OPS-3 P2, D6, D10; ML-19 D38; ML-37 D27
        _, resp = self.post(form("IMG 0001.jpg", JPEG))
        answer = resp.read()
        line = self.line(resp)
        rid = resp.getheader("X-Request-Id")
        timings = {k: line.pop(k) for k in ("read_ms", "check_ms", "canonicalize_ms", "crossing_ms", "to_headers_ms",
                                            "preview_build_ms", "to_preview_ms", "to_segmentation_ms", "to_end_ms",
                                            "total_ms", "peak_mb", "swap_mb", "canonicalize_wait_ms", "queue_wait_ms")}
        # OPS-8 D19: the queue as this photo found it; the estimate's value depends on the photos answered before.
        self.assertIsInstance(line.pop("eta_s_at_entry"), int)
        self.assertRegex(line.pop("ts"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00$")
        self.assertEqual(line, {
            "kind": "request", "request_id": rid, "method": "POST", "endpoint": "/analyze", "status": 200,
            "outcome": "relayed", "filename": "IMG 0001.jpg", "ext": ".jpg", "format": "jpeg", "bytes": len(JPEG),
            "canonical": "canonicalized", "canonical_settings": "front: float e3 q90 18/15 MP", "width": 64,
            "height": 48, "bits": 8, "canonical_bytes": len(front(JPEG, "beans.jpg")),
            "queue_places_free": 10, "ahead_at_entry": 0,
            # the host's lines, not the preview nor the progress lines
            "relayed_bytes": sum(len(ln) + 1 for ln in answer.split(b"\n")[:-1]
                                 if b'"progress"' not in ln and b'"preview"' not in ln)})
        for k, v in timings.items():
            self.assertIsInstance(v, int, k)
            self.assertGreaterEqual(v, 0, k)
        # to_preview_ms on the front's own clock, from the stream's opening; the host's from the photo's last byte.
        self.assertLessEqual(timings["preview_build_ms"], timings["to_preview_ms"])
        self.assertGreaterEqual(timings["to_end_ms"] - timings["to_segmentation_ms"], 900, "the lines are a second apart")
        self.assertLessEqual(timings["to_headers_ms"], timings["to_segmentation_ms"])
        self.assertGreaterEqual(timings["total_ms"], timings["to_end_ms"] + timings["crossing_ms"])

    def test_the_log_line_of_a_photo_sent_canonical(self):   # OPS-22 D3: re-encoded, so no as_sent any more
        canon = canonical.canonicalize(JPEG, "beans.jpg")
        _, resp = self.post(form("beans.jxl", canon))
        resp.read()
        line = self.line(resp)
        self.assertEqual({k: line.get(k) for k in ("filename", "ext", "format", "bytes", "canonical", "canonical_bytes",
                                                   "width")},
                         {"filename": "beans.jxl", "ext": ".jxl", "format": "jxl", "bytes": len(canon),
                          "canonical": "canonicalized", "canonical_bytes": len(front(canon, "beans.jxl")), "width": 64})

    def test_each_refusal_is_logged_by_kind(self):   # OPS-3 P2, D13's failures by kind
        def cases():
            yield "not_an_image", form("notes.txt", b"some text"), 400
            yield "unreadable", form("beans.jpg", JPEG[:200]), 200   # OPS-30 D6: once admitted, an error line
            yield "no_photo", form(None, b""), 400
            yield "too_large", form("beans.jpg", JPEG + b"\x00" * check_service.MAX_UPLOAD_BYTES), 413
            with mock.patch.object(check_service, "MAX_PIXELS", 48 * 64 - 1):
                yield "too_many_pixels", form("beans.jpg", JPEG), 200
            with mock.patch.object(check_service.canonical, "encode", side_effect=MemoryError("no room")):
                yield "failed", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply = 502   # ML-37 D26: past the preview, a 200 whose outcome is the host's
            yield "offline", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply = 400
            yield "failed", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply = 503
            yield "busy", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply = "stream"
            yield "relayed", form("beans.jpg", JPEG), 200
            with full_queue(self.service):   # OPS-8 D12, D19: the page's busy, the log's queue_full
                yield "queue_full", form("beans.jpg", JPEG), 503
        for outcome, body, status in cases():
            with self.subTest(outcome):
                _, resp = self.post(body)
                resp.read()
                line = self.line(resp)
                self.assertEqual((line["status"], line["outcome"]), (status, outcome))
                if outcome == "busy":
                    self.assertEqual(line.get("upstream_status"), 503 if status == 200 else None)
        self.assertEqual(self.line(resp).get("format"), "jpeg")
        line = log_line(self.log_dir, next(ln["request_id"] for ln in reversed(log_lines(self.log_dir))
                                           if ln["outcome"] == "not_an_image"))
        self.assertEqual((line["filename"], line["ext"], line["bytes"], line.get("format")), ("notes.txt", ".txt", 9, None))
        line = log_line(self.log_dir, next(ln["request_id"] for ln in reversed(log_lines(self.log_dir))
                                           if ln["outcome"] == "offline"))
        self.assertEqual(line["upstream_status"], 502)

    def test_an_unreachable_inference_host_is_logged_with_its_error(self):
        service = self.serve(f"http://127.0.0.1:{free_port()}")   # nothing listens there
        _, resp = self.post(form("beans.jpg", JPEG), server=service)
        resp.read()
        line = self.line(resp)
        self.assertEqual((line["outcome"], line["error"]), ("offline", "ConnectionRefusedError"))

    def test_the_probe_marker_is_logged_and_nothing_else_a_visitor_puts_there(self):   # OPS-3 D14
        for sent, logged in (("verify", "verify"), ("anything", None), (None, None)):
            with self.subTest(sent=sent):
                _, resp = self.post(form("beans.jpg", b"some text"),
                                    headers={} if sent is None else {"X-Coffee-CV-Probe": sent})
                resp.read()
                self.assertEqual(self.line(resp).get("probe"), logged)

    def test_a_filename_is_capped_and_always_one_line(self):   # OPS-3 D10, D17's layer 2
        for encoded, kept in ((b"a%0Ab%0D%0A%22c%00.jpg", 'a\nb\r\n"c\x00.jpg'), (b"x" * 300 + b".jpg", "x" * 200)):
            with self.subTest(kept=kept[:12]):
                body = form("beans.jpg", b"some text").replace(b'filename="beans.jpg"', b"filename*=utf-8''" + encoded)
                _, resp = self.post(body)
                resp.read()
                self.assertEqual(self.line(resp)["filename"], kept)
        for raw in (self.log_dir / check_service.LOG_FILE).read_bytes().splitlines():
            json.loads(raw)

    def test_no_line_holds_an_address_and_nothing_goes_to_stderr(self):   # OPS-3 D9: no IP; the journal keeps start-up
        with mock.patch("sys.stderr") as stderr:
            for body in (form("beans.jpg", JPEG), form("beans.jpg", b"some text")):
                _, resp = self.post(body)
                resp.read()
                self.line(resp)
        stderr.write.assert_not_called()
        self.assertNotIn("127.0.0.", (self.log_dir / check_service.LOG_FILE).read_text())

    def test_a_rotated_log_is_reopened(self):   # logrotate moves the file; the next line starts a new one
        path = self.log_dir / check_service.LOG_FILE
        _, resp = self.post(form("beans.jpg", b"some text"))
        resp.read()
        self.line(resp)
        path.rename(path.with_suffix(".jsonl.1"))
        self.addCleanup(lambda: path.with_suffix(".jsonl.1").unlink(missing_ok=True))
        _, resp = self.post(form("beans.jpg", b"some text"))
        resp.read()
        rid = self.line(resp)["request_id"]
        self.assertEqual([ln["request_id"] for ln in log_lines(self.log_dir)], [rid])

    def test_an_answer_that_is_not_http_is_offline(self):
        FakeInferenceHost.reply = "garbage"
        self.assertEqual(self.after_the_preview(form("beans.jpg", JPEG)),
                         (200, ["preview", "error"], {"part": "error", **OFFLINE_LINE}))

    def test_an_answer_that_never_starts_is_offline_after_the_answers_timeout(self):
        """The photo has crossed; the answer's reads get ANSWER_TIMEOUT_S, not the upload's longer one (OPS-16 D8)."""
        FakeInferenceHost.release.clear()
        self.addCleanup(FakeInferenceHost.release.set)
        with mock.patch.multiple(check_service, UPLOAD_TIMEOUT_S=30, ANSWER_TIMEOUT_S=0.3):
            t0 = time.monotonic()
            self.assertEqual(self.after_the_preview(form("beans.jpg", JPEG)),
                             (200, ["preview", "error"], {"part": "error", **OFFLINE_LINE}))
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(len(FakeInferenceHost.seen), 1, "the photo never crossed")

    @real_data   # about 3 s: canonicalizing a 3 MP photo of noise, twice
    def test_an_upload_that_stalls_is_offline_after_the_uploads_timeout(self):
        """An inference host that takes the connection and never reads: the whole upload gets UPLOAD_TIMEOUT_S."""
        stalled = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(stalled.close)
        held = []
        threading.Thread(target=lambda: held.append(stalled.accept()[0]), daemon=True).start()
        self.addCleanup(lambda: [s.close() for s in held])
        service = self.serve(f"http://127.0.0.1:{stalled.getsockname()[1]}")
        # More than loopback's buffers hold, as forwarded: a canonical photo of noise (4.8 MB), which the front
        # re-encodes to 3.8 MB (OPS-22 D3).
        noise = np.random.default_rng(1).integers(0, 255, (1500, 2000, 3), dtype=np.uint8)
        photo = canonical.canonicalize(imagecodecs.png_encode(noise))
        with mock.patch.multiple(check_service, UPLOAD_TIMEOUT_S=0.3, ANSWER_TIMEOUT_S=30):
            t0 = time.monotonic()
            self.assertEqual(self.after_the_preview(form("beans.jpg", photo), server=service),
                             (200, ["preview", "error"], {"part": "error", **OFFLINE_LINE}))
        self.assertLess(time.monotonic() - t0, 5)

    def test_a_query_string_still_reaches_the_app(self):
        _, resp = self.post(form("beans.jpg", JPEG), path="/analyze?source=agent")
        resp.read()
        self.assertEqual(resp.status, 200)
        self.assertEqual(FakeInferenceHost.seen[0]["path"], "/analyze?source=agent")

    def test_a_request_without_a_length_is_refused(self):
        for length in (None, "many"):
            with self.subTest(length=length), socket.create_connection(self.service.server_address, timeout=10) as s:
                head = "POST /analyze HTTP/1.1\r\nHost: front\r\n"
                head += f"Content-Length: {length}\r\n" if length else ""
                s.sendall((head + "\r\n").encode())
                reply = b""
                while chunk := s.recv(4096):   # the service closes the connection after its answer
                    reply += chunk
                self.assertRegex(reply, rb"^HTTP/1\.[01] (400|411) ")
                self.assertIn(b'"error"', reply)
        self.assertEqual(FakeInferenceHost.seen, [])

    def test_the_cap_is_the_photos_own_size_not_the_forms(self):
        photo = JPEG + b"\x00" * (check_service.MAX_UPLOAD_BYTES - len(JPEG))   # exactly the cap: its form is larger
        _, resp = self.post(form("beans.jpg", photo, skip_crop=True))
        resp.read()
        self.assertEqual(resp.status, 200)
        status, payload = self.answer(form("beans.jpg", photo + b"\x00"))
        self.assertEqual((status, payload), (413, {"error": "this photo is 40.1 MB; the limit is 40 MB"}))

    def test_one_photo_crosses_at_a_time(self):
        """A second photo waits in the queue while the first crosses and is answered (OPS-8 D1; D11 before, a 503);
        tests/test_front_queue.py tests the queue itself."""
        FakeInferenceHost.release.clear()
        first = threading.Thread(target=lambda: self.post(form("beans.jpg", JPEG))[1].read())
        first.start()
        for _ in range(100):
            if FakeInferenceHost.seen:
                break
            time.sleep(0.02)
        _, resp = self.post(form("beans.jpg", JPEG))
        self.assertEqual(json.loads(next_line(resp))["part"], "preview")
        self.assertEqual(json.loads(resp.readline())["stage"], "queued")
        self.assertEqual(len(FakeInferenceHost.seen), 1)
        FakeInferenceHost.release.set()
        self.assertEqual([ln["part"] for ln in lines(resp)], ["segmentation", "classification"])
        first.join(10)
        self.assertEqual(len(FakeInferenceHost.seen), 2)

    def test_the_fronts_request_id_crosses_and_comes_back(self):   # OPS-3 D8
        _, resp = self.post(form("beans.jpg", JPEG), headers={"X-Request-Id": RID})
        resp.read()
        self.assertEqual(resp.getheader("X-Request-Id"), RID)
        [seen] = FakeInferenceHost.seen
        self.assertEqual(seen["headers"]["X-Request-Id"], RID)

    def test_a_missing_or_malformed_request_id_is_replaced_by_one_in_nginxs_form(self):   # OPS-3 P1
        for sent in (None, "", "abcd1234", RID.upper(), RID + "0", "g" * 32, f"{RID}, {RID}"):
            with self.subTest(sent=sent):
                FakeInferenceHost.seen.clear()
                _, resp = self.post(form("beans.jpg", JPEG), headers={} if sent is None else {"X-Request-Id": sent})
                resp.read()
                [seen] = FakeInferenceHost.seen
                made = seen["headers"]["X-Request-Id"]
                self.assertRegex(made, r"^[0-9a-f]{32}$")
                self.assertNotEqual(made, sent)
                self.assertEqual(resp.getheader("X-Request-Id"), made)

    def test_every_answer_of_its_own_carries_the_request_id(self):   # OPS-3 P1: the page needs it for its timeline
        def refusals():
            yield "not an image", form("beans.jpg", b"some text"), 400
            yield "no photo", form(None, b""), 400
            yield "over the cap", form("beans.jpg", JPEG + b"\x00" * check_service.MAX_UPLOAD_BYTES), 413
            with mock.patch.object(check_service.canonical, "encode", side_effect=MemoryError("no room")):
                yield "failed, once admitted", form("beans.jpg", JPEG), 200   # OPS-30 D6
            FakeInferenceHost.reply = 502
            yield "offline, past the preview", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply, FakeInferenceHost.echo_id = 503, False
            yield "the inference host's busy, with no id", form("beans.jpg", JPEG), 200
            FakeInferenceHost.reply, FakeInferenceHost.echo_id = "stream", True
            with full_queue(self.service):
                yield "busy", form("beans.jpg", JPEG), 503
        for name, body, status in refusals():
            with self.subTest(name):
                _, resp = self.post(body, headers={"X-Request-Id": RID})
                resp.read()
                self.assertEqual((resp.status, resp.getheader("X-Request-Id")), (status, RID))

    def test_a_browsers_form_in_any_case_and_an_encoded_filename(self):
        body = form("beans.jpg", JPEG).replace(b'filename="beans.jpg"', b"filename*=utf-8''caf%C3%A9.jpg")
        _, resp = self.post(body, headers={"Content-Type": f"Multipart/Form-Data; boundary={BOUNDARY}"})
        resp.read()
        self.assertEqual(resp.status, 200)


class FrontEnvironment(unittest.TestCase):
    """The front's own environment (webapp/front/pyproject.toml) has every library coffeecv.canonical imports, the ones
    it imports only inside a function too. OPS-22's first release failed every photo over 18 MP with a 500: the front
    downscales those since OPS-22, through cv2, which the front had left out while it refused everything cv2 was for."""

    DISTRIBUTIONS = {"cv2": "opencv-python-headless", "PIL": "pillow", "pillow_heif": "pillow-heif", "rawpy": "rawpy",
                     "imagecodecs": "imagecodecs", "numpy": "numpy"}

    def test_every_library_canonicalization_imports_is_the_fronts(self):
        import ast
        import tomllib
        tree = ast.parse((REPO / "coffeecv" / "canonical.py").read_text())
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
            {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and not n.level}
        third_party = imported - set(sys.stdlib_module_names) - {"coffeecv", "__future__"}
        self.assertIn("cv2", third_party)
        unknown = third_party - set(self.DISTRIBUTIONS)
        self.assertEqual(unknown, set(), "name the distribution of each new import above")
        front = tomllib.loads((REPO / "webapp" / "front" / "pyproject.toml").read_text())
        have = {d.split("==")[0].split(">")[0].strip().lower() for d in front["project"]["dependencies"]}
        for module in sorted(third_party):
            with self.subTest(module):
                self.assertIn(self.DISTRIBUTIONS[module], have)


class Timelines(unittest.TestCase):
    """POST /timeline (OPS-3 P3, D7, D17's layer 2, D23): checked against the schema, written as one line of its own
    kind, never behind the photo's gate, and no more than the daily cap."""

    @classmethod
    def setUpClass(cls):
        cls.log_dir = Path(tempfile.mkdtemp(prefix="check-service-log-"))
        cls.addClassCleanup(shutil.rmtree, cls.log_dir, ignore_errors=True)
        cls.service = cls.serve()

    @classmethod
    def serve(cls):
        server = check_service.make_server(("127.0.0.1", 0), "http://127.0.0.1:9", cls.log_dir)   # never reached
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        return server

    def send(self, body, server=None, headers: dict | None = None, method: str = "POST"):
        """The answer to a timeline (an object, sent as JSON, or bytes as they are), already read."""
        body = json.dumps(body).encode() if isinstance(body, dict) else body
        conn = http.client.HTTPConnection("127.0.0.1", (server or self.service).server_address[1], timeout=10)
        self.addCleanup(conn.close)
        conn.request(method, "/timeline", body=body, headers={
            "Content-Type": "text/plain;charset=UTF-8", "X-Request-Id": uuid.uuid4().hex, **(headers or {})})
        resp = conn.getresponse()
        resp.read()
        return resp

    def line(self, resp) -> dict:
        return log_line(self.log_dir, resp.getheader("X-Request-Id"))

    def test_a_timeline_is_written_as_one_line_of_its_own_kind(self):
        sent = timeline(probe="verify")
        resp = self.send(sent, headers={"X-Coffee-CV-Probe": "verify"})
        self.assertEqual(resp.status, 204)
        line = self.line(resp)
        self.assertRegex(line.pop("ts"), r"^\d{4}-\d\d-\d\dT")
        self.assertEqual(line, {"kind": "timeline", "request_id": resp.getheader("X-Request-Id"), "probe": "verify",
                                "timeline": sent})

    def test_an_example_named_in_the_releases_list(self):
        resp = self.send(timeline(control="example", example="ethiopia-green", pick_ms=None, download_ms=300))
        self.assertEqual(resp.status, 204)
        self.assertEqual(self.line(resp)["timeline"]["example"], "ethiopia-green")

    def test_each_refusal_is_a_400_and_a_line_that_repeats_nothing_sent(self):
        for name, body in (("unknown key", timeline(**{"ua": "Mozilla\n<b>"})),
                           ("outside its set", timeline(control="Mozilla\n<b>")),
                           ("negative time", timeline(total_ms=-1)), ("huge time", timeline(total_ms=10**9)),
                           ("malformed id", timeline(request_id="Mozilla")),
                           ("unknown example", timeline(control="example", example="Mozilla\n<b>")),
                           ("not json", b"Mozilla\n<b>"), ("empty", b"")):
            with self.subTest(name):
                resp = self.send(body)
                self.assertEqual(resp.status, 400)
                line = self.line(resp)
                self.assertEqual((line["kind"], line["endpoint"], line["status"], line["outcome"]),
                                 ("request", "/timeline", 400, "refused"))
                self.assertNotIn("Mozilla", json.dumps(line))
        for raw in (self.log_dir / check_service.LOG_FILE).read_bytes().splitlines():
            json.loads(raw)

    def test_an_oversized_body_is_a_413(self):
        body = json.dumps(timeline()).encode() + b" " * timeline_schema.MAX_BODY
        resp = self.send(body)
        self.assertEqual(resp.status, 413)
        self.assertEqual(self.line(resp)["outcome"], "too_large")

    def test_a_timeline_never_takes_the_photos_gate(self):
        with full_queue(self.service):
            self.assertEqual(self.send(timeline()).status, 204)

    def test_a_get_is_refused(self):
        self.assertEqual(self.send(b"", method="GET").status, 405)

    def test_past_the_daily_cap_timelines_are_dropped_and_counted_in_the_next_request_line(self):   # D23
        service = self.serve()
        one = len(json.dumps({"ts": "2026-11-09T00:00:00.000+00:00", "kind": "timeline", "request_id": "0" * 32,
                              "timeline": timeline()})) + 1
        with mock.patch.object(check_service, "TIMELINE_DAILY_BYTES", one + 10), \
                mock.patch.object(check_service, "utc_day", return_value="2026-11-09"):
            self.assertEqual(self.send(timeline(), server=service).status, 204)
            self.assertEqual(self.send(timeline(), server=service).status, 503)
            self.assertEqual(self.send(b"{", server=service).status, 400)   # its refusal line is not written either
            conn = http.client.HTTPConnection("127.0.0.1", service.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            conn.request("POST", "/analyze", body=form("beans.jpg", b"some text"),
                         headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(log_line(self.log_dir, resp.getheader("X-Request-Id"))["timelines_dropped"], 2)
            self.assertEqual(self.send(timeline(), server=service).status, 503)
        with mock.patch.object(check_service, "TIMELINE_DAILY_BYTES", one + 10), \
                mock.patch.object(check_service, "utc_day", return_value="2026-11-10"):
            self.assertEqual(self.send(timeline(), server=service).status, 204, "a new day starts a new cap")


class Options(unittest.TestCase):
    """Under systemd the unit gives no flags: front.env, in the release, names the address and the inference host."""

    ENV = {"COFFEE_CV_FRONT_LISTEN": "127.0.0.1:8100", "COFFEE_CV_INFERENCE_URL": "http://inference.test:12346"}

    def test_from_the_environment(self):
        self.assertEqual(check_service.options([], self.ENV),
                         (("127.0.0.1", 8100), "http://inference.test:12346", Path("/var/log/coffee-cv-front")))
        self.assertEqual(check_service.options([], {**self.ENV, "LOGS_DIRECTORY": "/tmp/x"})[2], Path("/tmp/x"))

    def test_a_flag_wins(self):
        self.assertEqual(check_service.options(["--listen", "127.0.0.1:9", "--log-dir", "/tmp/y"], self.ENV),
                         (("127.0.0.1", 9), "http://inference.test:12346", Path("/tmp/y")))

    def test_an_ipv6_address(self):
        self.assertEqual(check_service.options(["--listen", "[::1]:8100"], self.ENV)[0], ("::1", 8100))

    def test_neither_is_refused(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            check_service.options([], {})


if __name__ == "__main__":
    unittest.main()
