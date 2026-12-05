"""A timeline's schema (GLOSSARY.md "Timeline"; ticket OPS-3 D7, D16, D17's layer 2): what the page sends to
POST /timeline, once per photo, and what the check service writes and the reading script (coffeecv/timelines.py)
reads. Stdlib only: it ships to the front with the check service (webapp/deploy/release_manifest.py, FRONT_CODE).

The page sends only what the browser alone knows (D17's layer 1): which control sent the photo, the example if it was
one, its own times, its upload attempts and how the photo ended. The photo's name, format and size and every host's
time come from the hosts' own lines, joined by request ID. So nothing here is free text: every key is known, every
value is from a fixed set, a time, an ID in nginx's form, or an example named in examples.json. Anything else is
refused, and the refusal never repeats what was sent.

The page's times, whole milliseconds on the browser's clock (performance.now()), one per step of the ticket's §2
table that the page measures:

    pick_ms                1   the control's tap until the file arrived (not for an example or a re-run)
    download_ms            2   an example's JPEG XL downloaded
    size_check_ms          3   the size check
    place_wait_ms          6p  the photo held in the browser while the queue was full, from the first GET /queue until
                               the first upload began (version 3)
    to_preview_ms          13  the last attempt's upload sent until the preview line arrived
    preview_drawn_ms       14  the preview line arrived until the photo was drawn
    to_segmentation_ms     13s the last attempt's upload sent until the segmentation line arrived (version 2)
    segmentation_drawn_ms  14s the segmentation line arrived until its mask and box were drawn (version 2)
    to_answer_ms           16  the last attempt's upload sent until the classification arrived
    answer_shown_ms        16  the classification arrived until it was shown
    total_ms               17  the tap (or the re-run's click) until the outcome was on screen

Version 2 (ticket ML-37 D25): the preview line is the front's, sent before the photo crosses (D15), and the host's mask
and box come in a segmentation line of their own (D24). In a version-1 line the preview line was the host's and held
the mask and the box, so its to_preview_ms and preview_drawn_ms are those of the picture with them. The page sends
VERSION only; the reading script reads READ_VERSIONS, since the front's logs keep version-1 lines.

Version 3 (ticket OPS-8 D16, D19, D26): the front queues photos. The page asks GET /queue before it uploads and holds
the photo while no place is free (place_wait_ms); a visitor may cancel, before or after the upload (the outcome
cancelled); and the answer's progress lines are kept, in `progress`: the first line of each stage and number of photos
ahead, in order, at most MAX_PROGRESS, each with its stage, ahead (while queued only, at least 1), eta_s (whole
seconds, at least 1) and at_ms (the last attempt's upload sent until the line arrived). The heartbeat lines between
are not kept: they change only eta_s.

Version 4 (ticket OPS-30 D3, D7, D11): the answer opens at admission, so its progress lines start there: first
waiting_to_canonicalize, with its photos ahead (from 0, MIN_AHEAD), then canonicalizing, then as at version 3. A
version-3 line keeps version 3's stages. The upload's percentage on the page (D4) is not kept.

and per upload attempt, in order (steps 4-6): its request ID from the answer's X-Request-Id (none if it never got
an answer), its status (0 if none), connect_ms (DNS, TCP and TLS, from Resource Timing, when the browser gives one),
upload_ms (the attempt's start until the upload had left the browser), headers_ms (from then until the status
arrived), and wait_ms (the wait after it, before the next attempt: a busy retry's, or since version 3 the wait for a
place after a 503 lost the race for the last one). The page keeps its last MAX_ATTEMPTS.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from coffeecv import answer_parts

VERSION = 4
READ_VERSIONS = (1, 2, 3, 4)
# The controls that send a photo (OPS-17 D7): Choose Photo (the photo picker; on iOS and the desktop it also offers a
# file browser and the camera), Select File (Android's file browser, OPS-21), the camera button, and an example.
CONTROLS = ("choose_photo", "select_file", "camera", "example")
# How the photo ended (the ticket's §7): answered (the classification shown, a refusal by the model included), failed
# (the app's error part), refused_on_page (over the size cap, before any upload), refused (a 4xx or 500 before the
# answer: the front's checks or the app's), busy (still busy after the page's retries), offline, unreachable (no
# answer at all), cut (the answer stopped before its classification), abandoned (another photo picked, or the page
# left, before the outcome), download_failed (an example's photo could not be fetched), cancelled (the visitor's
# Cancel, before or after the upload: version 3, OPS-8 D26). Busy is a version-2 page's end; since version 3 the page
# waits for a place instead (D16), and busy is only the front's error line's word.
# Four of them are the error outcomes (GLOSSARY.md "Error outcome"; ML-37 D26), the words of the answer's error line,
# which the page reads as its own: since OPS-30 (D6) refused too, canonicalization's refusals coming after the answer
# has opened. The answer-parts module owns them (OPS-32 D4).
OFFLINE, BUSY, FAILED, REFUSED = answer_parts.ERROR_OUTCOMES
OUTCOMES = ("answered", FAILED, "refused_on_page", REFUSED, BUSY, OFFLINE, "unreachable", "cut", "abandoned",
            "download_failed", "cancelled")
TIMES_V1 = ("pick_ms", "download_ms", "size_check_ms", "to_preview_ms", "preview_drawn_ms", "to_answer_ms",
            "answer_shown_ms", "total_ms")
TIMES_V2 = ("pick_ms", "download_ms", "size_check_ms", "to_preview_ms", "preview_drawn_ms", "to_segmentation_ms",
            "segmentation_drawn_ms", "to_answer_ms", "answer_shown_ms", "total_ms")
TIMES = ("pick_ms", "download_ms", "size_check_ms", "place_wait_ms", "to_preview_ms", "preview_drawn_ms",
         "to_segmentation_ms", "segmentation_drawn_ms", "to_answer_ms", "answer_shown_ms", "total_ms")
ATTEMPT_TIMES = ("connect_ms", "upload_ms", "headers_ms", "wait_ms")
# A progress line's stages, in the order a photo passes them (OPS-8 D9; the answer-parts module's, OPS-32 D1): version
# 4's from admission (OPS-30 D7), version 3's from the canonical photo's making.
STAGES = answer_parts.STAGES
STAGES_V3 = (answer_parts.QUEUED, answer_parts.CROSSING, answer_parts.CLASSIFYING)
# The stages whose lines carry the photos ahead, each with its fewest (OPS-8 D8, OPS-30 D7; the answer-parts module's).
MIN_AHEAD = answer_parts.MIN_AHEAD
# A kept progress line's keys: the answer's progress line's, less its part, and when it arrived.
PROGRESS_KEYS = ("stage", "ahead", "eta_s", "at_ms")
MAX_MS = 600_000       # 10 minutes: no step of a photo takes longer
MAX_ATTEMPTS = 8       # the page keeps its last 8 (a lost race for a place is an attempt, OPS-8 D16)
# The first of each stage and photos ahead: at most 10 ahead (the places' other 9 and the photo answered), told from
# 10 to 0 at the canonicalizer, then canonicalizing, queued behind the last of them, crossing and classifying, 15
# (OPS-30 D11; 12 at version 3), with room.
MAX_PROGRESS = 18
MAX_AHEAD = 100        # photos ahead (OPS-8 D8): the queue's 10 places and the photo answered, with room
MAX_ETA_S = 3600       # an estimate, whole seconds (D10); the page sends at most this
MAX_BODY = 4096        # bytes (D23): a real timeline is well under 2 KB
PROBE = "verify"       # the deploy's own checks (D14)
REQUEST_ID = re.compile(r"[0-9a-f]{32}")   # nginx's $request_id (D8)

_TIMES = {1: TIMES_V1, 2: TIMES_V2, 3: TIMES, 4: TIMES}   # each version's times, by READ_VERSIONS
_STAGES = {3: STAGES_V3, 4: STAGES}   # each version's progress stages, from version 3
_REQUIRED = {"v", "request_id", "control", "outcome", "attempts"}
_KEYS = {v: _REQUIRED | {"rerun_of", "example", "probe", *times} | ({"progress"} if v >= 3 else set())
         for v, times in _TIMES.items()}
_ATTEMPT_KEYS = {"request_id", "status", *ATTEMPT_TIMES}


class Invalid(ValueError):
    """A timeline refused, saying which known key is wrong, never what was sent."""


def example_names(path: Path) -> frozenset[str]:
    """The example names in examples.json (OPS-16 D13); none if it cannot be read, so no example timeline passes."""
    try:
        return frozenset(e["name"] for e in json.loads(Path(path).read_text())["examples"])
    except (OSError, ValueError, KeyError, TypeError):
        return frozenset()


def parse(body: bytes, examples: frozenset[str] | set[str]) -> dict:
    """A POST /timeline body: UTF-8 JSON, with no NaN or Infinity and no key twice, then check()."""
    def no_constant(name):
        raise Invalid("not a number")

    def no_duplicates(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise Invalid("a key given twice")
        return dict(pairs)

    try:
        data = json.loads(body.decode("utf-8"), parse_constant=no_constant, object_pairs_hook=no_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise Invalid("not UTF-8 JSON") from None
    return check(data, examples)


def check(data: object, examples: frozenset[str] | set[str] | None, versions: tuple[int, ...] = (VERSION,)) -> dict:
    """`data` if it is a timeline the schema knows, at one of `versions`; else Invalid. `examples` None takes any
    example name: for a line the check service has already held to the release's list (the reading script, which
    reads READ_VERSIONS)."""
    if not isinstance(data, dict):
        raise Invalid("not an object")
    version = data.get("v")
    if isinstance(version, bool) or version not in versions:
        raise Invalid(f"v is not {' or '.join(map(str, versions))}")
    if set(data) - _KEYS[version]:
        raise Invalid("an unknown key")
    for key in sorted(_REQUIRED - set(data)):
        raise Invalid(f"no {key}")
    _one_of(data, "control", CONTROLS)
    _one_of(data, "outcome", OUTCOMES)
    _id(data["request_id"], "request_id", none=True)
    if "rerun_of" in data:
        _id(data["rerun_of"], "rerun_of")
    if (data["control"] == "example") != ("example" in data):
        raise Invalid("example is given with, and only with, the example control")
    if "example" in data and (not isinstance(data["example"], str)
                              or examples is not None and data["example"] not in examples):
        raise Invalid("example is not in examples.json")
    if "probe" in data and data["probe"] != PROBE:
        raise Invalid("probe is not the deploy's")
    for key in _TIMES[version]:
        if key in data:
            _ms(data[key], key)
    attempts = data["attempts"]
    if not isinstance(attempts, list) or len(attempts) > MAX_ATTEMPTS:
        raise Invalid(f"attempts is not a list of at most {MAX_ATTEMPTS}")
    for attempt in attempts:
        if not isinstance(attempt, dict) or "status" not in attempt:
            raise Invalid("an attempt is not an object with a status")
        if set(attempt) - _ATTEMPT_KEYS:
            raise Invalid("an attempt has an unknown key")
        _id(attempt.get("request_id"), "an attempt's request_id", none=True)
        status = attempt["status"]
        if not _int(status) or not (status == 0 or 100 <= status <= 599):
            raise Invalid("an attempt's status is not 0 or an HTTP status")
        for key in ATTEMPT_TIMES:
            if key in attempt:
                _ms(attempt[key], f"an attempt's {key}")
    if "progress" in data:
        _progress(data["progress"], _STAGES[version])
    return data


# How each of the answer-parts module's problems with a kept progress line is refused, the first found in this order
# (`fewest` the stage's fewest ahead). The words never repeat what was sent.
_ONLY_BEFORE_THE_TURN = "a progress line's ahead is given with, and only with, a stage before the photo's turn"
_PROGRESS_REFUSALS = {
    answer_parts.UNKNOWN_KEYS: "a progress line has an unknown key",
    answer_parts.UNKNOWN_STAGE: "a progress line's stage is not one of the schema's",
    answer_parts.OUT_OF_ORDER: "a progress line's stage comes before one kept before it",
    answer_parts.NO_AHEAD: _ONLY_BEFORE_THE_TURN,
    answer_parts.AHEAD_WHERE_NONE: _ONLY_BEFORE_THE_TURN,
    answer_parts.AHEAD_OUT_OF_RANGE: "a progress line's ahead is not a whole number from {fewest} to " + str(MAX_AHEAD),
    answer_parts.ETA_S: f"a progress line's eta_s is not whole seconds from 1 to {MAX_ETA_S}",
}


def _progress(lines, stages: tuple[str, ...]) -> None:
    """The progress lines (OPS-8 D8, D9; OPS-30 D7) in the version's `stages`, each held to the answer-parts module's
    check of one line (OPS-32 D9) within the schema's bounds: known keys, its stage in order, ahead before the photo's
    turn only, from MIN_AHEAD, and eta_s. at_ms and the count are the timeline's own."""
    if not isinstance(lines, list) or len(lines) > MAX_PROGRESS:
        raise Invalid(f"progress is not a list of at most {MAX_PROGRESS}")
    last = None
    for line in lines:
        if not isinstance(line, dict):
            raise Invalid("a progress line is not an object")
        problems = answer_parts.progress_line_problems(line, stages, after=last, keys=PROGRESS_KEYS,
                                                       max_ahead=MAX_AHEAD, max_eta_s=MAX_ETA_S)
        for kind, refusal in _PROGRESS_REFUSALS.items():
            if kind in problems:
                raise Invalid(refusal.format(fewest=problems[kind]))
        last = line["stage"] if last is None else max(last, line["stage"], key=stages.index)
        if "at_ms" not in line:
            raise Invalid("a progress line has no at_ms")
        _ms(line["at_ms"], "a progress line's at_ms")


def _int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ms(value, name: str) -> None:
    if not _int(value) or not 0 <= value <= MAX_MS:
        raise Invalid(f"{name} is not whole milliseconds from 0 to {MAX_MS}")


def _one_of(data: dict, key: str, values: tuple[str, ...]) -> None:
    if data[key] not in values or not isinstance(data[key], str):
        raise Invalid(f"{key} is not one of the schema's")


def _id(value, name: str, none: bool = False) -> None:
    if value is None and none:
        return
    if not isinstance(value, str) or not REQUEST_ID.fullmatch(value):
        raise Invalid(f"{name} is not a request ID")
