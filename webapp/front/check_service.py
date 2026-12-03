"""The front's check service (ADR 0031, ticket OPS-15 P1; ADR 0033, ticket ML-19 P9; ADR 0043, ticket ML-37 P4): POST
/analyze from the front's nginx, checked, canonicalized, then answered in a stream of its own: the preview first, made
here, while the photo is forwarded to the inference host, whose lines follow as they arrive.

    python webapp/front/check_service.py --listen 127.0.0.1:8100 --inference http://<tailnet address>:12346

It refuses an upload over 40 MB (ML-19 D23; OPS-15 D15 and OPS-16 D8 before) and a file in no accepted format
(upload_check; ADR 0034, OPS-18). Then the photo becomes its
canonical photo (coffeecv.canonical, ML-19 D12, D35), made with the front's own settings (canonical.FRONT_SETTINGS,
OPS-22 D1, ADR 0036: kept up to 18 MP, over that area-averaged to at most 15 MP; the store's float colour path since ML-37 D12; quality 90,
effort 3), not the store's. Every upload is canonicalized here, an already canonical one (each of the page's examples)
included: ML-19 D17's pass-through is gone (OPS-22 D3). A photo over the pixel ceiling (D38; a RAW one over its own,
D24) is refused with a 413 from its header before any pixel is decoded, and one that cannot be read is the 400 the
inference host gives. Those refusals, and a full queue's, are HTTP statuses: they come before the answer's stream
opens (ML-37 D16, OPS-8 D12).

Photos wait in a queue here (ADR 0044, ticket OPS-8; photo_queue.py): one is admitted while one of serving.toml's
places (10) is free, else refused with a 503, the busy message and Retry-After (D12). The upload is spooled to the
service's private /tmp as it is read, and its canonical photo written there once made (D22). Canonicalization and the
preview's making go one photo at a time, in arrival order (D7, D13); then the photo waits, its stream open, for its
turn to cross, one at a time in arrival order, the photo being answered holding no place. Between the preview and the
host's first line, the answer carries {"part": "progress", "stage": "queued" | "crossing" | "classifying", "ahead": N,
"eta_s": T} lines, on every change and at least every heartbeat_s, ahead only while queued (D8, D9, D10, D14). A
visitor whose connection closes is dropped at any stage before the photo has crossed (D2, D11); one gone while the
host classifies is logged as having left then, the host's answer read out to its end (D19). GET /queue says
{"free", "ahead", "eta_s", "retry_s"} (D16). On SIGTERM every waiter gets an offline error line (D18).

Once the canonical photo is made, the answer opens: a 200 of NDJSON lines (ADR 0023), unbuffered by the front's nginx
(X-Accel-Buffering: no). Its first line is the preview, {"part": "preview", "jpeg": <base64>} (ML-37 D15, D24): the
photo's model picture, made here from the canonical photo just made (coffeecv.preview), on a thread of its own while
the photo crosses. The inference host's lines are relayed after it, never before (its segmentation, then the
classification or an error). A preview that cannot be made is left out and logged; the host's lines still go (D23).
The form goes on
with the canonical photo in place of the visitor's (named <stem>.jxl), every other field and header as sent; the
original is never stored or forwarded (D21). An inference host that cannot be reached, or whose app is down behind its
nginx, is "the classifier is offline" (D12), its 503 "busy", and any other refusal "failed": each, the stream being
open, an error line {"part": "error", "outcome": ..., "message": ...} after the preview (ML-37 D26). Every request
keeps the ID the front's nginx made for it (OPS-3 D8): forwarded to the inference host, and on every answer.

On http.server (D19): a thread per request, the queue's places plus the photo being answered (the front's nginx gates
at places + 2), but never more than one canonicalizing (with the store's settings, up to about 21 s and 460 MB at
60 MP, analysis/ml19/p8/README.md; with the front's, about 7.8 s since ML-37, OPS-8 §2) and one crossing. Since ML-19 the service is no longer standard-library only: it
imports the release's coffeecv.canonical, with training's decoders, colour management and encoder at training's
versions (coffeecv.lock_check).

It logs one JSON line per request to a file of its own (OPS-3 D9, requests.jsonl in systemd's LogsDirectory), with
no client IP: it never sees one; the proxy's stream block logs the visitor's IP per session (D20). The line is what
this service alone knows of the photo's timeline (OPS-3 D6): the visitor's original, its name, extension, detected
format and size (D10); the settings it was canonicalized with (OPS-22: "as_sent" in a line from before that, for a
photo sent canonical), its size, decoded depth, time and the process's peak and swapped memory while it was at work,
the preview's making included (ML-19 D38, ML-37 D27: the ceiling and MemoryMax are reviewed from these lines); the
preview's build and when it went out, on this service's clock from the stream's opening, or why it was not made
(preview_build_ms, to_preview_ms, preview_error); the crossing to the inference host, and its answer's headers, first
line (to_segmentation_ms) and end as they passed, from the photo's last byte. After a host refusal past the preview,
status is the stream's 200, upstream_status the host's and outcome the word the error line carries (ML-37 D26). The
queue's own (OPS-8 D19): the places free when it arrived (queue_places_free), the photos ahead and the estimate it
was admitted with (ahead_at_entry, eta_s_at_entry), its waits for the canonicalizer and in the queue
(canonicalize_wait_ms, queue_wait_ms), and the outcomes queue_full and left_queue, with left_stage.
Only its start-up line goes to stderr, for the journal.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import logging
import math
import mmap
import os
import re
import select
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import NamedTuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import WatchedFileHandler
from urllib.parse import unquote, urlsplit

from pathlib import Path, PurePath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the release's root: coffeecv/
import photo_queue  # noqa: E402
from photo_queue import CANONICALIZER_GATE, CLOSED, CROSSING_GATE, LEFT  # noqa: E402
from upload_check import HEAD_BYTES, refusal  # noqa: E402

from coffeecv import canonical, preview, timeline_schema  # noqa: E402
from webapp import serving  # noqa: E402


def limits(config: dict) -> dict[str, int]:
    """The check service's limits, from webapp/serving.toml's [front] (ticket OPS-8 D17, ADR 0045), in bytes, pixels and
    seconds, by the module names below."""
    front = config["front"]
    return {"MAX_UPLOAD_BYTES": front["max_upload_mb"] * 2**20, "FORM_ALLOWANCE": front["form_allowance_kb"] * 1024,
            "MAX_PIXELS": front["max_pixels"], "RAW_MAX_PIXELS": front["raw_max_pixels"],
            "UPLOAD_TIMEOUT_S": front["upload_timeout_s"], "ANSWER_TIMEOUT_S": front["answer_timeout_s"]}


# Read once, at start-up (OPS-8 D17): a file that is not what serving.py expects stops the service here, never at a
# photo. The values, and why each is what it is, are in the file; main() logs them.
SERVING = serving.load()
_LIMITS = limits(SERVING)


def return_large_blocks(threshold: int = 2**20) -> bool:
    """OPS-8 D22, R3: every block of `threshold` bytes or more is its own mapping, given back to the system when freed.
    glibc's default threshold rises to the largest block freed (up to 32 MB), after which such blocks come from the
    thread's arena and stay the process's once freed: with a thread per waiting visitor, each having held its photo
    for the canonicalizer, that grew the process by about 6 MB a waiting photo (tests/test_front_queue.py, Memory).
    False where the C library is not glibc."""
    try:
        import ctypes
        return ctypes.CDLL("libc.so.6").mallopt(-3, threshold) == 1   # M_MMAP_THRESHOLD, fixed from here on
    except (OSError, AttributeError):
        return False


return_large_blocks()   # at start-up, before any photo
# ML-19 D23: the photo's own size, as the page measures it. Since the front canonicalizes, the photo that crosses the
# tunnel is the canonical one (at most about 14 MB at 60 MP, analysis/ml19/p4_sizes.md) and memory is held by the
# pixel ceilings below, so this cap only bounds an upload: room for every photo the ceilings take (a 12 MP DNG is
# 23 MB) and for a 200 MP JPEG (26-33 MB), refused by its pixels rather than its bytes. 10 MB before (OPS-16 D8).
MAX_UPLOAD_BYTES = _LIMITS["MAX_UPLOAD_BYTES"]
# The form around the photo (its boundaries, the part headers, skip_crop) is a few hundred bytes; the body may be this
# much over the photo's cap, and the front's nginx allows the same (its client_max_body_size, computed from both).
FORM_ALLOWANCE = _LIMITS["FORM_ALLOWANCE"]
# D16, OPS-16 D8: 10 MB crosses the tunnel in about 40 s (2.1 Mbit/s measured into yappy, 2026-11-02) and
# /analyze takes about 9-12 s there. The connect and the whole upload (sendall) get UPLOAD_TIMEOUT_S, then each read
# of the answer ANSWER_TIMEOUT_S: at most about 180 s before an answer starts, which the front's nginx outwaits
# (its proxy_read_timeout, tests/test_front_site.py).
UPLOAD_TIMEOUT_S = _LIMITS["UPLOAD_TIMEOUT_S"]
# ML-19 D38, decided by the owner 2026-11-04: the largest photo canonicalized here, in pixels, told from its header,
# 60 MP as canonical.KEEP_MAX_PIXELS (ticket ML-19 P8: 50 MP took 400 MB and 17 s on the front, an 8-bit 60 MP 461 MB
# and 21 s, under a 500M scope without swap; a 16-bit one is not measured). The unit's MemoryMax is 600M, swap allowed;
# the log lines are the review. D24: a RAW photo is developed at 16 bits through several full frames, so its own
# ceiling (a 12 MP DNG took 373 MB; a 50 MP one was killed at 500M): 16 MP, decided by the owner 2026-11-04.
MAX_PIXELS = _LIMITS["MAX_PIXELS"]
RAW_MAX_PIXELS = _LIMITS["RAW_MAX_PIXELS"]
ANSWER_TIMEOUT_S = _LIMITS["ANSWER_TIMEOUT_S"]
# OPS-22 D1: the front's own canonical photo, cheaper than the store's; the inference host reads both (ADR 0036).
SETTINGS = canonical.FRONT_SETTINGS
# What the service says for each of the ends it shares with the page's timeline (timeline_schema's outcome words): in
# an error line after the preview (ML-37 D26) or as a JSON answer's error. Offline: the inference host cannot be
# reached or its app is down (D12), or this service is stopping (OPS-8 D18); busy: a full queue (OPS-8 D12), and the
# front's nginx gate says the same; failed: a refusal of the inference host's that says nothing readable, or a failure
# here.
OFFLINE, BUSY, FAILED = timeline_schema.OFFLINE, timeline_schema.BUSY, timeline_schema.FAILED
MESSAGES = {OFFLINE: "the classifier is offline", BUSY: "the classifier is busy with another photo",
            FAILED: "could not process this photo"}
TOO_LARGE = f"this photo is over the {MAX_UPLOAD_BYTES // 2**20} MB limit"   # and so does the front's nginx's 413
# Statuses from the inference host's nginx that mean its app is not answering (stopped for a deploy, ADR 0026, or
# down): the classifier is offline, as when the host cannot be reached. Its 503 is busy (its nginx's gate, or the app's
# backstop, D11); any other refusal failed (ML-37 D26).
APP_DOWN = {502, 504}
REFUSAL_BYTES = 64 * 1024   # of a refusal's body read for its message
# Not forwarded to the inference host: the hop-by-hop headers (RFC 9110 §7.6.1) and the two this request sets again
# for its own hop, Host and Content-Length. Everything else the visitor's browser sent goes on (the app logs a coarse
# User-Agent). No visitor IP is among them: the front's nginx knows none and drops a forged one (D20).
# X-Request-Id is set again too: exactly one, in nginx's form (request_id).
NOT_FORWARDED = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
                 "proxy-authorization", "proxy-authenticate", "host", "content-length", "x-request-id"}
# The request ID (OPS-3 D8): nginx's $request_id, 32 lowercase hex characters, made by the front's nginx for every
# request and carried on every hop, so the front's, this service's and the inference host's lines and the page's
# timeline join on it.
REQUEST_ID = timeline_schema.REQUEST_ID
# The log (OPS-3 D9): one JSON line per request in LOG_FILE, in the directory systemd makes for the unit
# (LogsDirectory=coffee-cv-front) and names in $LOGS_DIRECTORY, rotated at 365 days
# (webapp/deploy/coffee-cv-front.logrotate.template). DEFAULT_LOG_DIR is the same directory, for a run outside systemd.
DEFAULT_LOG_DIR = "/var/log/coffee-cv-front"
LOG_FILE = "requests.jsonl"
FILENAME_CAP = 200   # the visitor's filename, kept (D10), up to this many characters
EXT_CAP = 16
ERROR_CAP = 300
# The deploy's own requests (OPS-3 D14): --verify sends this header and value, the log keeps it, the script leaves
# such requests out of the counts. A visitor who sends it hides only their own requests.
PROBE_HEADER, PROBE = "X-Coffee-CV-Probe", timeline_schema.PROBE
# POST /timeline (OPS-3 D7): the page's timeline of a photo, checked against coffeecv/timeline_schema.py, whose example
# names come from the release's list. D23: past this many bytes of /timeline's lines in a UTC day, the rest of the
# day's are dropped and counted in the next request line: a flood adds at most this much a day (about 2 MB once
# compressed), and a real day is a few hundred KB. The count starts again when the service restarts.
EXAMPLES_LIST = Path(__file__).resolve().parents[1] / "static" / "examples" / "examples.json"
TIMELINE_DAILY_BYTES = 20 * 2**20
# The queue's own words in the log line (OPS-8 D19): a photo refused because every place was taken (its 503 says
# busy, as the page's timeline does), and one whose visitor left while it waited, with left_stage beside it.
QUEUE_FULL, LEFT_QUEUE = "queue_full", "left_queue"
# OPS-8 D22: the upload, and then its canonical photo, wait in files here, never whole in memory: /tmp, which the
# unit's PrivateTmp makes the service's own, on disk and outside its MemoryMax. Read and written in chunks of this.
SPOOL_DIR = Path(tempfile.gettempdir())
CHUNK = 64 * 1024
# A form part's headers are a few hundred bytes; the photo's are looked for within this many after its boundary.
PART_HEADERS_CAP = 16 * 1024


def request_id(sent: str | None) -> str:
    """The ID the front's nginx sent, or, when there is none or it is not in nginx's form (a direct call), one made
    here in the same form."""
    return sent if sent is not None and REQUEST_ID.fullmatch(sent) else uuid.uuid4().hex


class PhotoSpan(NamedTuple):
    """Where the `photo` form field is in a body: its filename; its part, from just after its boundary to the next
    boundary (or the body's end); and its bytes within that part."""
    filename: str
    part_start: int
    part_end: int
    start: int
    end: int


def _boundary(content_type: str) -> bytes | None:
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not content_type.lower().startswith("multipart/form-data") or m is None:
        return None
    return b"--" + m[1].encode()


def photo_span(content_type: str, body) -> PhotoSpan | None:
    """The `photo` field of a multipart body, found by searching, never by splitting: `body` is the spooled upload
    mapped from disk (D22), and a split would copy all of it into memory. None when the form has none."""
    boundary = _boundary(content_type)
    if boundary is None:
        return None
    at = body.find(boundary)
    while at != -1:
        part_start = at + len(boundary)
        at = body.find(boundary, part_start)
        part_end = len(body) if at == -1 else at
        head_end = body.find(b"\r\n\r\n", part_start, min(part_end, part_start + PART_HEADERS_CAP))
        if head_end == -1:
            continue
        disposition = re.search(rb"(?im)^content-disposition:(.*)$", body[part_start:head_end])
        if disposition is None or not re.search(rb';\s*name="photo"', disposition[1]):
            continue
        start, end = head_end + 4, part_end
        if end - start >= 2 and body[end - 2:end] == b"\r\n":   # the line break before the next boundary is the form's
            end -= 2
        plain = re.search(rb';\s*filename="([^"]*)"', disposition[1])
        encoded = re.search(rb";\s*filename\*=[^']*'[^']*'([^;\s]+)", disposition[1])   # RFC 5987, as werkzeug reads
        filename = unquote(encoded[1].decode("ascii", "replace")) if encoded else \
            plain[1].decode("utf-8", "replace") if plain else ""
        return PhotoSpan(filename, part_start, part_end, start, end) if filename else None
    return None


def _photo(content_type: str, body: bytes) -> tuple[str, bytes, int] | None:
    """The `photo` form field's filename, its bytes and where they start in the body."""
    span = photo_span(content_type, body)
    return None if span is None else (span.filename, bytes(body[span.start:span.end]), span.start)


class SpooledBody:
    """The spooled upload, read back by byte range (os.pread) rather than mapped: once its checks are done its pages
    are the page cache's, never the process's, however long it waits (D22)."""

    def __init__(self, file, size: int):
        self.fd, self.size = file.fileno(), size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, span: slice) -> bytes:
        start, end, _ = span.indices(self.size)
        return os.pread(self.fd, max(0, end - start), start)


def photo_part_header(filename: str) -> bytes:
    """The forwarded photo part's headers (D21): the canonical photo under the visitor's name, kept to a safe alphabet
    because it goes into the header, with .jxl."""
    name = f"{re.sub(r'[^A-Za-z0-9._-]', '_', PurePath(filename).stem)[:100] or 'photo'}.jxl"
    return (f'\r\nContent-Disposition: form-data; name="photo"; filename="{name}"\r\n'
            "Content-Type: image/jxl\r\n\r\n").encode()


def reset_peak_memory() -> bool:
    """Resets the process's peak resident memory (VmHWM) to its current size (Linux 4.0+): requests are canonicalized
    one at a time, so the peak after one is its own. False where it cannot be reset: the peak is then the process's."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def process_memory_mb() -> tuple[int, int]:
    """(peak resident, swapped out) of this process, in MB, from /proc/self/status; (0, 0) where it cannot be read."""
    try:
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
        return tuple(round(int(status[k].split()[0]) / 1024) for k in ("VmHWM", "VmSwap"))
    except (OSError, KeyError, ValueError):
        return 0, 0


class JsonLines:
    """The service's log (OPS-3 D9): one JSON object per line, appended to a file that logrotate moves aside and the
    next line starts again (WatchedFileHandler, as the app's request log). json.dumps escapes every control and
    non-ASCII character, so a line is one line whatever a visitor sent. Opened at once: a log directory that cannot be
    written stops the service at its start, not at its first photo."""

    def __init__(self, path: Path):
        self.handler = WatchedFileHandler(path)
        self.handler.setFormatter(logging.Formatter("%(message)s"))

    def write(self, record: dict) -> None:
        self.write_line(json.dumps(record))

    def write_line(self, line: str) -> None:
        self.handler.handle(logging.makeLogRecord({"msg": line}))


def ms_since(t: float) -> int:
    return round((time.monotonic() - t) * 1000)


def utc_day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class DailyBudget:
    """What /timeline may write in a UTC day (D23), and how many lines it dropped past that, since last asked."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.written, self.dropped = "", 0, 0

    def take(self, size: int) -> bool:
        with self.lock:
            if (day := utc_day()) != self.day:
                self.day, self.written = day, 0
            if self.written + size > TIMELINE_DAILY_BYTES:
                self.dropped += 1
                return False
            self.written += size
            return True

    def take_dropped(self) -> int:
        with self.lock:
            dropped, self.dropped = self.dropped, 0
            return dropped


class CheckHandler(BaseHTTPRequestHandler):
    inference: tuple[str, int]   # set by make_server
    queue: photo_queue.Queue     # set by make_server: the places, the two gates and the estimate (OPS-8)
    heartbeat_s: float           # set by make_server: serving.toml's [queue]
    eof_check_s: float           # set by make_server: serving.toml's [queue]
    stop_drain_s: float          # set by make_server: serving.toml's [queue], how long a stop waits (D18)
    spool: Path                  # set by make_server: where uploads and canonical photos wait (D22)
    log: JsonLines               # set by make_server
    examples: frozenset[str]     # set by make_server: the release's example names
    budget: DailyBudget          # set by make_server
    server_version = "coffee-cv-front"
    sys_version = ""

    def setup(self):
        super().setup()
        # A request's own state: its place in the queue, its spooled files, and its answer's stream, which the
        # preview's thread, the progress lines and the relay share under out_lock.
        self.ticket: photo_queue.Ticket | None = None
        self.files: list = []
        self.mapped: mmap.mmap | None = None
        self.out_lock = threading.Lock()
        self.previewed = threading.Event()
        self.relaying = False
        self.gone_at: str | None = None   # the stage at which the visitor was found gone once the photo had its turn
        self.progress_key, self.progress_at = None, 0.0
        self.upstream: http.client.HTTPConnection | None = None

    def do_POST(self):  # noqa: N802
        """Answers, then writes the request's one line: what this service alone knows of it (OPS-3 P2), and never the
        client's address, which is the front's nginx's 127.0.0.1 anyway (D20). Then its place and its files go."""
        try:
            self.post()
        finally:
            self.end_request()

    def post(self):
        t0 = time.monotonic()
        self.request_id = request_id(self.headers.get("X-Request-Id"))
        path = urlsplit(self.path).path
        self.record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "kind": "request",
                       "request_id": self.request_id, "method": "POST", "endpoint": path}
        if self.headers.get(PROBE_HEADER) == PROBE:   # the deploy's own check (OPS-3 D14); any other value is not kept
            self.record["probe"] = PROBE
        if path == "/timeline":
            return self.timeline()
        outcome = "error"   # what the line says if this handler itself fails
        try:
            outcome = self.analyze() if path == "/analyze" else self.json(404, {"error": "not found"}, "not_found")
        finally:
            self.record.update(outcome=outcome, total_ms=ms_since(t0))
            if dropped := self.budget.take_dropped():
                self.record["timelines_dropped"] = dropped
            self.log.write(self.record)

    def do_GET(self):  # noqa: N802
        self.request_id = request_id(self.headers.get("X-Request-Id"))
        self.record = {}
        path = urlsplit(self.path).path
        if path == "/queue":   # OPS-8 D16: stateless, never a gate, not logged (the front's nginx logs and limits it)
            return self.json(200, self.queue.status(), "", {"Cache-Control": "no-store"})
        self.json(405 if path in ("/analyze", "/timeline") else 404,
                  {"error": f"use POST {path if path == '/timeline' else '/analyze'}"}, "")

    def timeline(self) -> None:
        """POST /timeline (OPS-3 D7, D16): a photo's timeline from the page, written as a line of kind "timeline" when
        coffeecv/timeline_schema.py accepts it, else refused with a 400 and a request line saying which key, never what
        was sent (D17's layer 2). The front's nginx caps the body, the rate and the Origin first (layer 3); the daily
        cap is here (D23). It never takes the photo's gate: a timeline is a few hundred bytes, written at once."""
        status, outcome, reason = 204, "written", None
        try:
            length = int(self.headers.get("Content-Length", ""))
            if length < 0:
                raise ValueError
        except ValueError:
            status, outcome = 411, "bad_length"
        else:
            if length > timeline_schema.MAX_BODY:
                status, outcome = 413, "too_large"   # unread: the connection is closed after the answer
            else:
                try:
                    sent = timeline_schema.parse(self.rfile.read(length), self.examples)
                except timeline_schema.Invalid as exc:
                    status, outcome, reason = 400, "refused", str(exc)
        if status == 204:
            line = json.dumps({"ts": self.record["ts"], "kind": "timeline", "request_id": self.request_id,
                               **({"probe": PROBE} if "probe" in self.record else {}), "timeline": sent})
        else:
            self.close_connection = True
            line = json.dumps({**self.record, "status": status, "outcome": outcome,
                               **({"reason": reason} if reason else {})})
        if self.budget.take(len(line) + 1):
            self.log.write_line(line)
        elif status == 204:
            status = 503
        if status == 204:
            self.send_response(204)
            self.send_header("X-Request-Id", self.request_id)
            self.end_headers()
        else:
            error = {411: "a Content-Length is required", 413: "this timeline is too large",
                     503: "no more timelines today"}.get(status, f"not a timeline: {reason}")
            self.json(status, {"error": error}, outcome)

    def analyze(self) -> str:
        """The photo's stages (OPS-8 D6-D14): read into the spool and checked, as before the queue; admitted, taking a
        place, or refused with a 503 and Retry-After (D12); waiting for the canonicalizer, silent (D7); canonicalized
        and previewed under the canonicalizer's gate, the stream opened (D13); queued, with progress lines (D9, D14);
        then its turn: its place freed, crossing, classifying, and the host's lines relayed."""
        if "Content-Length" not in self.headers:
            self.close_connection = True
            return self.json(411, {"error": "a Content-Length is required"}, "bad_length")
        try:
            length = int(self.headers["Content-Length"])
            if length < 0:
                raise ValueError
        except ValueError:
            self.close_connection = True
            return self.json(400, {"error": "a bad Content-Length"}, "bad_length")
        if length > MAX_UPLOAD_BYTES + FORM_ALLOWANCE:
            # Read and dropped, not left unread: a sender cut off mid-body sees a reset, not the 413. The front's nginx
            # caps the body at the same size first, so this is a backstop.
            left = length
            while left > 0 and (chunk := self.rfile.read(min(CHUNK, left))):
                left -= len(chunk)
            return self.json(413, {"error": TOO_LARGE}, "too_large")
        t = time.monotonic()
        body = self.spool_upload(length)
        if isinstance(body, str):
            return body
        self.record["read_ms"] = ms_since(t)
        t = time.monotonic()
        part = photo_span(self.headers.get("Content-Type", ""), body)
        if part is None:
            return self.json(400, {"error": "no photo uploaded"}, "no_photo")   # the app's wording (webapp/app.py)
        filename, size = part.filename, part.end - part.start
        head = body[part.start:min(part.end, part.start + HEAD_BYTES)]
        # The visitor's original, as sent (OPS-3 D10): its name, kept whole up to a cap, its format by its content.
        self.record.update(filename=filename[:FILENAME_CAP], ext=PurePath(filename).suffix.lower()[:EXT_CAP], bytes=size)
        if (fmt := canonical.recognise(head, filename)) is not None:
            self.record["format"] = fmt
        if size > MAX_UPLOAD_BYTES:
            self.record["check_ms"] = ms_since(t)
            # Rounded up, as the page rounds it: a photo just over the cap never reads as exactly the cap.
            return self.json(413, {"error": f"this photo is {math.ceil(size / 2**20 * 10) / 10:.1f} MB; the limit is "
                                            f"{MAX_UPLOAD_BYTES // 2**20} MB"}, "too_large")
        reason = refusal(filename, head)
        self.record["check_ms"] = ms_since(t)
        if reason is not None:
            return self.json(400, {"error": f"could not read this as an image: {reason}"}, "not_an_image")
        body = SpooledBody(self.upload, len(body))
        self.mapped.close()   # checked: from here the upload is read back by range, as it is needed

        # Admission (D6, D12): a place, or a 503 saying when to ask again. Every refusal is a status, before the stream.
        free = self.queue.status()["free"]
        ticket = self.queue.admit()
        if ticket is None:
            self.record["queue_places_free"] = 0
            if self.queue.closing:   # stopping for a deploy (D18)
                return self.json(503, {"error": MESSAGES[OFFLINE]}, OFFLINE)
            return self.json(503, {"error": MESSAGES[BUSY]}, QUEUE_FULL,
                             {"Retry-After": str(self.queue.status()["retry_s"])})
        self.ticket = ticket
        entry = self.queue.view(ticket)
        self.record.update(queue_places_free=free, ahead_at_entry=entry["ahead"], eta_s_at_entry=entry["eta_s"])

        # The canonicalizer's gate (D7, D13): its wait silent, the stream not open yet, but checked for a visitor gone.
        t = time.monotonic()
        got = self.queue.wait_for(ticket, CANONICALIZER_GATE, lambda view: self.visitor_there(), self.eof_check_s)
        self.record["canonicalize_wait_ms"] = ms_since(t)
        if got == LEFT:
            return self.left_queue(photo_queue.WAITING_TO_CANONICALIZE)
        if got == CLOSED:
            return self.json(503, {"error": MESSAGES[OFFLINE]}, OFFLINE)
        previewing = False
        try:
            raw = PurePath(filename).suffix.lower() in canonical.RAW_EXTENSIONS
            try:
                canon = self.canonicalize(body[part.start:part.end], filename, RAW_MAX_PIXELS if raw else MAX_PIXELS)
            except canonical.TooLarge:
                limit = (RAW_MAX_PIXELS if raw else MAX_PIXELS) / 1e6
                return self.json(413, {"error": f"this photo has too many pixels; the limit is {limit:.0f} MP"
                                                + (" for a camera RAW file" if raw else "")}, "too_many_pixels")
            except canonical.Unreadable as exc:
                return self.json(400, {"error": f"could not read this as an image: {exc}"}, "unreadable")
            except Exception as exc:   # noqa: BLE001 -- any other failure is an answer, not a dropped connection
                self.record["error"] = f"{type(exc).__name__}: {exc}"[:ERROR_CAP]
                return self.json(500, {"error": MESSAGES[FAILED]}, FAILED)
            self.record["canonical_bytes"] = len(canon)
            try:   # D22: it waits for its turn on disk, read back as it crosses
                canonical_file = self.spool_file("canonical")
                canonical_file.write(canon)
                canonical_file.flush()
            except OSError as exc:
                return self.spool_failed(exc)
            self.queue.canonicalized(ticket, len(canon))
            # ML-37 D15: the answer opens now; the preview is made beside the queue's wait, or the crossing for a photo
            # with nothing ahead, and goes out first. Its thread frees the canonicalizer once it is made (D13).
            self.open_stream()
            threading.Thread(target=self.send_preview, args=(canon, time.monotonic(), ticket), daemon=True).start()
            previewing = True
            del canon
        finally:
            if not previewing:   # refused: the next photo's turn at the canonicalizer, and its place freed (D6)
                self.queue.release_canonicalizer(ticket)
                self.queue.leave(ticket)
        try:
            # Queued (D9, D14): progress lines after the preview, on every change and every heartbeat.
            t = time.monotonic()
            got = self.queue.wait_for(ticket, CROSSING_GATE, self.tick_queued, self.eof_check_s)
            self.record["queue_wait_ms"] = ms_since(t)
            if got == LEFT:
                return self.left_queue(photo_queue.QUEUED)
            if got == CLOSED:   # D18: a deploy; the page says the classifier is offline
                return self.error_line(OFFLINE)
            if not self.visitor_there():   # D11: once more at its turn, before crossing
                return self.left_queue(photo_queue.QUEUED)
            return self.forward(ticket, body, part, canonical_file)
        finally:
            self.previewed.wait()   # the log line holds the preview's times

    def spool_upload(self, length: int):
        """The body, written to the spool as it is read, in chunks (D22), and mapped back from disk for the checks; or,
        when the spool cannot be written, the 500's outcome."""
        try:
            upload = self.spool_file("upload")
        except OSError as exc:
            return self.spool_failed(exc)
        left = length
        while left > 0 and (chunk := self.rfile.read(min(CHUNK, left))):
            left -= len(chunk)
            try:
                upload.write(chunk)
            except OSError as exc:
                return self.spool_failed(exc)
        try:
            upload.flush()
        except OSError as exc:
            return self.spool_failed(exc)
        size = length - left   # less than sent only when the visitor stopped sending
        if size == 0:
            return b""
        self.upload = upload
        self.mapped = mmap.mmap(upload.fileno(), size, access=mmap.ACCESS_READ)
        return self.mapped

    def spool_file(self, kind: str):
        """A new file in the spool, removed when the request ends, whatever its outcome (end_request)."""
        fd, path = tempfile.mkstemp(prefix=f"coffee-cv-{kind}-", dir=self.spool)
        self.files.append((f := os.fdopen(fd, "w+b"), path))
        return f

    def spool_failed(self, exc: OSError) -> str:
        """A spool that cannot be written (OPS-8 R6: the disk full, a quota): failed, logged with its error."""
        self.record["error"] = f"spool: {type(exc).__name__}: {exc}"[:ERROR_CAP]
        self.close_connection = True
        return self.json(500, {"error": MESSAGES[FAILED]}, FAILED)

    def end_request(self) -> None:
        """Every file it spooled removed (D22), then its place given back if it still held one: a stop's drain (D18)
        waits for the latter, so the files are gone before the service exits."""
        if self.mapped is not None:
            self.mapped.close()
        for f, path in self.files:
            f.close()
            Path(path).unlink(missing_ok=True)
        if self.ticket is not None:
            self.queue.done(self.ticket)

    def visitor_there(self) -> bool:
        """D11: whether the visitor's connection (the front's nginx's, which it closes when the visitor's closes) is
        still open: a poll that returns at once, then a peek at what is there, end of file meaning gone."""
        try:
            poll = select.poll()
            poll.register(self.connection, select.POLLIN)
            events = poll.poll(0)
            if not events:
                return True
            if events[0][1] & (select.POLLERR | select.POLLNVAL):
                return False
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) != b""
        except BlockingIOError:
            return True
        except (OSError, ValueError):
            return False

    def left_queue(self, stage: str) -> str:
        """A visitor who left while the photo waited (D2, D11): out of the queue, the others moved up, logged with the
        stage it was at. Nothing more is sent: there is no one to send it to."""
        self.queue.leave(self.ticket)
        self.record["left_stage"] = stage
        self.close_connection = True
        return LEFT_QUEUE

    def tick_queued(self, view: dict) -> bool:
        """While queued, at every change and every eof_check_s: the visitor still there, and a progress line if due."""
        return self.visitor_there() and self.progress(view)

    def progress(self, view: dict) -> bool:
        """A progress line (D9, D14), after the preview and before the host's first line: on every change of stage or
        of the photos ahead, else once every heartbeat. `ahead` only while queued (D8). A photo whose first line would
        be classifying, its crossing over before its preview went out, is told crossing first: every photo's lines
        start at queued or crossing (D9). False if it could not be written: the visitor has gone."""
        if not self.previewed.is_set():
            return True
        stage = view["stage"]
        key = (stage, view["ahead"] if stage == photo_queue.QUEUED else None)
        with self.out_lock:
            now = time.monotonic()
            if self.relaying or (key == self.progress_key and now - self.progress_at < self.heartbeat_s):
                return True
            stages = [photo_queue.CROSSING] if self.progress_key is None and stage == photo_queue.CLASSIFYING \
                else []
            lines = [{"part": "progress", "stage": s, **({"ahead": view["ahead"]} if s == photo_queue.QUEUED else {}),
                      "eta_s": view["eta_s"]} for s in [*stages, stage]]
            try:
                self.wfile.write(b"".join(json.dumps(line).encode() + b"\n" for line in lines))
                self.wfile.flush()
            except OSError:
                return False
            self.progress_key, self.progress_at = key, now
            return True

    def tick_answered(self, ticket: photo_queue.Ticket, stop: threading.Event) -> None:
        """Beside the crossing and the host's work, until the host's first line is relayed: progress lines on change and
        every heartbeat, and the visitor checked every eof_check_s. A crossing whose visitor has gone is stopped (D11);
        once crossed, the host's answer is waited out, as before the queue, and the visitor's leaving logged (D19)."""
        while not stop.wait(self.eof_check_s) and not self.relaying:
            view = self.queue.view(ticket)
            if self.visitor_there() and self.progress(view):
                continue
            self.gone_at = view["stage"]
            if view["stage"] == photo_queue.CROSSING and (sock := self.upstream.sock) is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return

    def canonicalize(self, data, filename: str, max_pixels: int) -> bytes:
        """The photo decoded and encoded with the front's settings (OPS-22 D1), an already canonical one too (D3: it is
        re-encoded, not passed on), noting in the log line the settings, what was decoded and the memory it took
        (ML-19 D38)."""
        t0, measured = time.monotonic(), reset_peak_memory()
        made = canonical.canonicalize_with(data, filename, SETTINGS, max_pixels)
        self.record.update(canonical="canonicalized", canonical_settings=SETTINGS.label,
                           canonicalize_ms=ms_since(t0), width=made.width, height=made.height, bits=made.bits)
        self.note_memory()
        if not measured:
            self.record["peak_since_start"] = True
        return made.canonical

    def note_memory(self) -> None:
        """The process's peak and swapped memory since canonicalize reset the peak: after the canonicalization, then
        again once the preview is made (ML-37 D27), so the line holds the request's peak however far it got."""
        self.record["peak_mb"], self.record["swap_mb"] = process_memory_mb()

    def open_stream(self) -> None:
        """The answer's 200 and headers (ML-37 D16): NDJSON, which the front's nginx must not buffer (OPS-7 D11), ended
        by this connection's close."""
        self.send_response(200)
        self.record["status"] = 200
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-Id", self.request_id)
        self.end_headers()
        self.close_connection = True

    def send_preview(self, canon: bytes, opened: float, ticket: photo_queue.Ticket) -> None:
        """The answer's first line (ML-37 D15, D24), on its own thread; `previewed` set once it has gone out or
        failed, since every later line waits for it, then the canonicalizer freed for the next photo (D13). A preview
        that cannot be made is left out, its error in the log line (D23); one that cannot be sent finds the visitor
        gone, which the queue's check or the relay meets too."""
        try:
            t = time.monotonic()
            try:
                line = json.dumps({"part": "preview",
                                   "jpeg": base64.b64encode(preview.from_canonical(canon)).decode("ascii")}).encode() + b"\n"
            except Exception as exc:   # noqa: BLE001 -- the classification is still worth having (D23)
                self.record["preview_error"] = f"{type(exc).__name__}: {exc}"[:ERROR_CAP]
                return
            del canon
            self.record["preview_build_ms"] = ms_since(t)
            try:
                with self.out_lock:
                    self.wfile.write(line)
                    self.wfile.flush()
            except OSError:
                return
            self.record["to_preview_ms"] = ms_since(opened)
        finally:
            self.note_memory()
            self.previewed.set()
            self.queue.release_canonicalizer(ticket)

    def forward(self, ticket: photo_queue.Ticket, body, part: PhotoSpan, canonical_file) -> str:
        """Its turn: sends the form on, the canonical photo in the visitor's photo's place (D21), streamed from the
        spool (D22), and relays the answer's lines after the preview. The log line's crossing_ms is the connection and
        the whole upload; its to_*_ms of the host's answer count from the upload's last byte (OPS-3 D6, steps 9-16).
        A completed crossing and answer join the estimate's medians (D10)."""
        t = time.monotonic()
        header = photo_part_header(part.filename)
        canonical_bytes = canonical_file.tell()
        total = part.part_start + len(header) + canonical_bytes + 2 + (len(body) - part.part_end)
        conn = self.upstream = http.client.HTTPConnection(*self.inference, timeout=UPLOAD_TIMEOUT_S)
        stop = threading.Event()
        ticker = threading.Thread(target=self.tick_answered, args=(ticket, stop), daemon=True)
        self.progress(self.queue.view(ticket))   # crossing, at once: a change of stage
        ticker.start()
        crossing_s = host_s = None
        try:
            try:
                conn.putrequest("POST", self.path, skip_accept_encoding=True)
                for k, v in self.headers.items():   # items(), not a dict: a header sent twice goes on twice
                    if k.lower() not in NOT_FORWARDED:
                        conn.putheader(k, v)
                conn.putheader("X-Request-Id", self.request_id)
                conn.putheader("Content-Length", str(total))
                conn.endheaders()
                deadline = t + UPLOAD_TIMEOUT_S   # the connect and the whole upload, as one sendall had it
                canonical_file.seek(0)
                for piece in self.form_pieces(body, part, header, canonical_file):
                    if (left := deadline - time.monotonic()) <= 0:
                        raise TimeoutError("the upload outlasted its timeout")
                    conn.sock.settimeout(left)
                    conn.sock.sendall(piece)
                sent = time.monotonic()
                self.record["crossing_ms"] = ms_since(t)
                self.queue.crossed(ticket)
                self.progress(self.queue.view(ticket))   # classifying, at once
                conn.sock.settimeout(ANSWER_TIMEOUT_S)   # the photo has crossed: from here, each read of the answer
                resp = conn.getresponse()
                self.record["to_headers_ms"] = ms_since(sent)
            except (OSError, http.client.HTTPException) as exc:   # refused, unreachable, timed out, not HTTP
                conn.close()
                if self.gone_at is not None:
                    return self.left_queue(self.gone_at)
                self.record["error"] = type(exc).__name__
                return self.error_line(OFFLINE)
            try:
                outcome = self.relay(resp, sent)
            finally:
                conn.close()
            if outcome == "relayed":
                crossing_s, host_s = sent - t, self.record["to_end_ms"] / 1000
            return outcome
        finally:
            stop.set()
            ticker.join()
            self.queue.answered(ticket, crossing_s, host_s)

    @staticmethod
    def form_pieces(body, part: PhotoSpan, header: bytes, canonical_file):
        """The forwarded form, chunk by chunk: the parts before the photo's, read from the spooled upload; the photo's
        part with the canonical photo, read from its own file; the parts after it."""
        for at in range(0, part.part_start, CHUNK):
            yield body[at:min(part.part_start, at + CHUNK)]
        yield header
        while chunk := canonical_file.read(CHUNK):
            yield chunk
        yield b"\r\n"
        for at in range(part.part_end, len(body), CHUNK):
            yield body[at:min(len(body), at + CHUNK)]

    def relay(self, resp: http.client.HTTPResponse, sent: float) -> str:
        """The inference host's answer: its lines as they arrive (ADR 0023; read1 returns what is there, so the
        segmentation goes out before the classification exists), or its refusal as an error line (ML-37 D26). Its
        first line ends the progress lines (D9). A visitor gone before that first line went out left while classifying
        (D19): the answer is still read to its end, the host's turn held as before the queue, and nothing relayed. One
        gone later, or a host that stops mid-answer, is cut, as before the queue."""
        gone = self.gone_at is not None or not self.visitor_there()
        if resp.status != 200:
            self.record["upstream_status"] = resp.status
            if gone:
                return self.left_queue(photo_queue.CLASSIFYING)
            if resp.status in APP_DOWN:
                return self.error_line(OFFLINE)
            if resp.status == 503:
                return self.error_line(BUSY)
            return self.error_line(FAILED, self.refusal_message(resp))
        self.previewed.wait()
        self.progress(self.queue.view(self.ticket))   # a photo that crossed while its preview was made: its stage, once
        sent_bytes, outcome = 0, "relayed"
        segmentation_pending = True   # the host's first line (ML-37 D24): when its end has gone out, D27
        try:
            while chunk := resp.read1(65536):
                if sent_bytes == 0 and (gone or self.gone_at is not None or not self.visitor_there()):
                    gone = True
                    continue
                with self.out_lock:
                    self.relaying = True
                    self.wfile.write(chunk)
                    self.wfile.flush()
                sent_bytes += len(chunk)
                if segmentation_pending and b"\n" in chunk:
                    self.record["to_segmentation_ms"], segmentation_pending = ms_since(sent), False
        except (OSError, http.client.HTTPException) as exc:
            # Either side gone mid-answer (IncompleteRead: the inference host's): the visitor's answer ends where it
            # was cut, as when the app fails mid-answer, and the page says so.
            self.record["error"], outcome = type(exc).__name__, "cut"
        self.record.update(to_end_ms=ms_since(sent), relayed_bytes=sent_bytes)
        return self.left_queue(photo_queue.CLASSIFYING) if gone else outcome

    @staticmethod
    def refusal_message(resp: http.client.HTTPResponse) -> str:
        """What the inference host's refusal says, from its JSON body's error, else FAILED's message."""
        try:
            message = json.loads(resp.read(REFUSAL_BYTES)).get("error")
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            message = None
        return message[:ERROR_CAP] if isinstance(message, str) and message else MESSAGES[FAILED]

    def error_line(self, outcome: str, message: str | None = None) -> str:
        """The answer's last line when the inference host gives none of its own (ML-37 D26), or when the service stops
        while the photo waits (OPS-8 D18): the outcome's word, one of MESSAGES', which the page maps to its own, and
        what to say, the outcome's message unless the host said something. After the preview, as every line of the
        host's would be."""
        message = MESSAGES[outcome] if message is None else message
        self.previewed.wait()
        try:
            with self.out_lock:
                self.relaying = True
                self.wfile.write(json.dumps({"part": "error", "outcome": outcome, "message": message}).encode() + b"\n")
                self.wfile.flush()
        except OSError as exc:
            self.record["error"] = type(exc).__name__
        return outcome

    def json(self, status: int, payload: dict, outcome: str, headers: dict[str, str] | None = None) -> str:
        """Sends a JSON answer of this service's own; returns `outcome`, the log line's word for it."""
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.record["status"] = status
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-Id", self.request_id)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        return outcome

    def log_message(self, *args):
        pass   # do_POST logs its own line, without the client address http.server would print


def make_server(listen: tuple[str, int], inference_url: str, log_dir: Path, config: dict | None = None,
                spool_dir: Path | None = None) -> ThreadingHTTPServer:
    """The service: its queue's settings from `config` (serving.toml's, SERVING, unless a test gives its own) and its
    spool in `spool_dir` (/tmp unless given)."""
    url = urlsplit(inference_url)
    if url.scheme != "http" or not url.hostname or url.path not in ("", "/"):
        raise SystemExit(f"--inference wants http://<host>:<port>, got {inference_url!r}")
    queue = (config or SERVING)["queue"]
    handler = type("Handler", (CheckHandler,), {
        "inference": (url.hostname, url.port or 80), "log": JsonLines(log_dir / LOG_FILE),
        "examples": timeline_schema.example_names(EXAMPLES_LIST), "budget": DailyBudget(),
        "queue": photo_queue.Queue(places=queue["places"], window=queue["median_window"],
                                   retry_s=(queue["retry_s_min"], queue["retry_s_max"])),
        "heartbeat_s": queue["heartbeat_s"], "eof_check_s": queue["eof_check_s"], "stop_drain_s": queue["stop_drain_s"],
        "spool": spool_dir or SPOOL_DIR})
    server = ThreadingHTTPServer(listen, handler)
    server.daemon_threads = True
    return server


def stop(server: ThreadingHTTPServer) -> None:
    """OPS-8 D18, on SIGTERM: no photo admitted any more, and each waiting visitor told the classifier is offline (an
    error line, or a 503 for one whose stream is not open yet), waited for up to serving.toml's stop_drain_s. The photo
    being answered is not waited for: the exit cuts it, as before the queue."""
    handler = server.RequestHandlerClass
    handler.queue.close()
    handler.queue.drain(handler.stop_drain_s)


def options(argv: list[str], env: Mapping[str, str]) -> tuple[tuple[str, int], str, Path]:
    """(host, port) to serve on, the inference host's URL and the log's directory: the flags, else front.env's
    variables, which the release's unit loads (webapp/deploy/coffee-cv-front.service.template), and for the log
    systemd's $LOGS_DIRECTORY."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", default=env.get("COFFEE_CV_FRONT_LISTEN"),
                    help="host:port to serve on, loopback behind the front's nginx (default: $COFFEE_CV_FRONT_LISTEN)")
    ap.add_argument("--inference", default=env.get("COFFEE_CV_INFERENCE_URL"),
                    help="the inference host's site, http://<tailnet address>:<port> (default: $COFFEE_CV_INFERENCE_URL)")
    ap.add_argument("--log-dir", default=env.get("LOGS_DIRECTORY"),
                    help=f"where {LOG_FILE} is written (default: $LOGS_DIRECTORY, which systemd sets from the unit's "
                         f"LogsDirectory=, else {DEFAULT_LOG_DIR})")
    args = ap.parse_args(argv)
    if not args.listen or not args.inference:
        ap.error("--listen and --inference, or COFFEE_CV_FRONT_LISTEN and COFFEE_CV_INFERENCE_URL, are required")
    host, _, port = args.listen.rpartition(":")
    return (host.strip("[]"), int(port)), args.inference, Path(args.log_dir or DEFAULT_LOG_DIR)


def main() -> None:
    listen, inference, log_dir = options(sys.argv[1:], os.environ)
    server = make_server(listen, inference, log_dir)
    # The journal's one line: each request's goes to the log file.
    read = " ".join(f"{section}.{k}={v}" for section in ("front", "queue") for k, v in SERVING[section].items())
    sys.stderr.write(f"check service on {listen[0]}:{listen[1]}, forwarding to {inference}, "
                     f"logging to {log_dir / LOG_FILE}, limits from webapp/serving.toml: {read}\n")

    def on_sigterm(signum, frame):   # systemd's stop, at a deploy (OPS-8 D18)
        stop(server)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_sigterm)
    server.serve_forever()


if __name__ == "__main__":
    main()
