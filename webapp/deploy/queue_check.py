"""--verify's check of the front's queue (ticket OPS-8 D28), through the domain:

    python webapp/deploy/queue_check.py --url https://DOMAIN --photo PATH --top1 ID

Two copies of the photo are sent to /analyze at once: the one the front takes second must be told it waits with one
photo ahead (a progress line `stage: queued, ahead: 1`, D8; a visitor's photo there too counts down to it), and both
must then be answered with ID as their top-1. Then GET /queue must answer 200 with its four keys (D16) and be readable
by a page on another site (D25): Access-Control-Allow-Origin `*`, and Retry-After exposed beside X-Request-Id (D12).
Every request plays a caller on another site, as verify's own POST does (OPS-19 D7), and is marked as the deploy's
(OPS-3 D14). About as long as two photos one after the other.

Prints one line per check in verify's own words (`ok    <what>: <got>`, `FAIL  <what>: got '<got>', want '<want>'`)
and exits 1 on any failure, which rolls a full deploy back. Standard library only, and the deploying tree's
coffeecv/answer_parts.py, which reads the answers and names their parts and stages (OPS-32): deploy tooling, never in a
release. A front release from before OPS-8 has no queue: deploy_webapp.sh notes that and does not run this.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo's root: coffeecv/, as check_service.py's
from coffeecv import answer_parts  # noqa: E402

ORIGIN = "https://verify.invalid"   # deploy_webapp.sh's VERIFY_ORIGIN: its lines in the front's access log are its own
HEADERS = {"User-Agent": "coffee-cv-verify", "X-Coffee-CV-Probe": "verify", "Origin": ORIGIN}
TIMEOUT_S = 300   # the second photo waits for the first's whole turn, then its own
KEYS = "ahead, eta_s, free, retry_s"   # GET /queue's body (D16), sorted
EXPOSED = "X-Request-Id, Retry-After"   # the front's Access-Control-Expose-Headers since OPS-8 (D12)
WAITED = f"{answer_parts.QUEUED}, ahead 1"
TWO = "public /analyze, two at once"


def _aheads(answer: str) -> list[int]:
    """The photos ahead each queued progress line of `answer` told; a line that is not a JSON object is no part of
    them."""
    return [p.get("ahead") for p in answer_parts.read_answer(answer)
            if p.get("part") == answer_parts.PROGRESS and p.get("stage") == answer_parts.QUEUED]


def waited(answers: list[str]) -> str:
    """What the photo that waited behind the other was told while queued: "queued, ahead 1" once the other alone was
    ahead of it; the counts it was told otherwise; or that neither photo was queued."""
    for answer in answers:
        aheads = _aheads(answer)
        if aheads:
            return WAITED if 1 in aheads else f"{answer_parts.QUEUED}, ahead " + ", ".join(map(str, aheads))
    return "neither photo was queued"


def top1(answer: str) -> str:
    """An answer's top-1 country, its refusal, its error, or "-" without a classification: its last part, as the
    answer-parts module reads it (OPS-33)."""
    parts = answer_parts.read_answer(answer)
    last = answer_parts.last_part(parts)
    if last is None:
        return "-"
    if last.error_outcome is not None:
        return f"error: {last.part.get('message', '?')}"
    top = answer_parts.top1(parts)
    if top is not None:
        return top
    return "-" if last.part.get("ranked") else last.part.get("verdict", "-")   # a ranking without an id, or none


class _Results:
    """Says each check's line in verify's words and counts the failures."""

    def __init__(self, say: Callable[[str], None]):
        self.say, self.fails = say, 0

    def __call__(self, what: str, got: str, want: str) -> bool:
        if got == want:
            self.say(f"ok    {what}: {got}")
            return True
        self.say(f"FAIL  {what}: got '{got}', want '{want}'")
        self.fails += 1
        return False


def _open(opener: urllib.request.OpenerDirector, req: urllib.request.Request) -> tuple[int | str, dict, bytes]:
    """Status, headers (each name's values joined by ", ") and body; a status in words when nothing answered."""
    try:
        with opener.open(req, timeout=TIMEOUT_S) as resp:
            status, headers, body = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        status, headers, body = exc.code, exc.headers, exc.read()
    except OSError as exc:
        return f"no answer ({type(exc).__name__})", {}, b""
    return status, {k.lower(): ", ".join(headers.get_all(k)) for k in set(headers.keys())}, body


def _post(opener: urllib.request.OpenerDirector, url: str, photo: Path) -> tuple[int | str, str]:
    boundary = uuid.uuid4().hex
    kind = mimetypes.guess_type(photo.name)[0] or "application/octet-stream"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="{photo.name}"\r\n'
            f"Content-Type: {kind}\r\n\r\n").encode() + photo.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    status, _, answer = _open(opener, urllib.request.Request(
        f"{url}/analyze", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", **HEADERS}))
    return status, answer.decode(errors="replace")


def two_at_once(url: str, photo: Path, want_top1: str, say: Callable[[str], None],
                opener: urllib.request.OpenerDirector | None = None) -> bool:
    """Sends the photo twice at once; the one that waited is the second. True if every check passed."""
    opener = opener or urllib.request.build_opener()
    got: list[tuple[int | str, str]] = [("no answer", ""), ("no answer", "")]
    start = threading.Barrier(2)

    def send(i: int) -> None:
        start.wait()
        got[i] = _post(opener, url, photo)

    threads = [threading.Thread(target=send, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not _aheads(got[1][1]) and _aheads(got[0][1]):
        got.reverse()   # whichever the front took first
    result = _Results(say)
    for name, (status, _) in zip(("first", "second"), got):
        result(f"{TWO}: the {name}'s answer", f"HTTP {status}", "HTTP 200")
    result(f"{TWO}: the second's progress", waited([a for _, a in got]), WAITED)
    for name, (_, answer) in zip(("first", "second"), got):
        result(f"{TWO}: the {name}'s top-1", top1(answer), want_top1)
    return result.fails == 0


def queue_status(url: str, say: Callable[[str], None], opener: urllib.request.OpenerDirector | None = None) -> bool:
    """GET /queue as a page on another site reads it. True if every check passed."""
    status, headers, body = _open(opener or urllib.request.build_opener(),
                                  urllib.request.Request(f"{url}/queue", headers=HEADERS))
    result = _Results(say)
    if result("public GET /queue", str(status), "200"):
        try:
            queue = json.loads(body)
        except ValueError:
            queue = None
        if not isinstance(queue, dict):
            keys = "not a JSON object"
        else:
            keys = ", ".join(sorted(queue))
            if not all(type(v) is int for v in queue.values()):
                keys += " (not all whole numbers)"
        result("public GET /queue: its keys", keys, KEYS)
    result("    its Access-Control-Allow-Origin", headers.get("access-control-allow-origin", "-"), "*")
    result("    its Access-Control-Expose-Headers", headers.get("access-control-expose-headers", "-"), EXPOSED)
    return result.fails == 0


def check(url: str, photo: Path, want_top1: str, say: Callable[[str], None],
          opener: urllib.request.OpenerDirector | None = None) -> int:
    """Both checks, saying one line each; 1 if any failed, else 0."""
    url = url.rstrip("/")
    ok = two_at_once(url, photo, want_top1, say, opener)
    ok = queue_status(url, say, opener) and ok
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True, help="the domain's URL, https://DOMAIN (verify's PUBLIC_URL)")
    ap.add_argument("--photo", required=True, type=Path, help="the photo sent twice: verify's smoke photo")
    ap.add_argument("--top1", required=True, help="the top-1 each answer must have: the release's expected one")
    args = ap.parse_args()
    sys.exit(check(args.url, args.photo, args.top1, lambda line: print(line, flush=True)))


if __name__ == "__main__":
    main()
