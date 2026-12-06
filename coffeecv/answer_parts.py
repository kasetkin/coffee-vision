"""An answer's parts (ticket OPS-32, D1): the words /analyze's answer uses and the rules its lines follow, said once.

An answer (GLOSSARY.md "Answer") is what the front streams back for one admitted photo, from its admission to its
classification or its error: a sequence of parts, one JSON object per line (GLOSSARY.md "Part"). The front writes its
progress lines through progress_lines, its preview line through preview_line, and its error line, as the host writes
its own, through error_line (OPS-33 D1, D3); --verify (webapp/deploy/answer_check.py) reads an answer through
read_answer.
The module reads a whole answer (OPS-33): what it came to (last_part) and its classification's top-1 id (top1), the
front's preview line (fronts_preview), what is wrong with it against the lines a
release writes (answer_problems), and what is wrong with a run of progress lines (progress_run_problems, one line's
being progress_line_problems), which --verify and the timeline's schema (coffeecv/timeline_schema.py), checking the
progress lines a page kept with its own stage list for its version, both call. This module names problems; each
caller words them itself (OPS-32 D9), so none of --verify's words ship to the front. Stdlib only: it ships to the front (webapp/deploy/release_manifest.py,
FRONT_CODE). The copies outside Python (the page's lists, openapi.json, llms.txt) are held to it by one test (OPS-32 D3).
"""
from __future__ import annotations

import base64
import json
from typing import NamedTuple

# The parts (ADR 0023, 0043, 0044): the front's progress and preview lines (OPS-8 D9, ML-37 D15), the host's
# segmentation and classification (ML-37 D24), and an error line that ends an answer without a classification.
PROGRESS, PREVIEW, SEGMENTATION, CLASSIFICATION, ERROR = "progress", "preview", "segmentation", "classification", "error"
PARTS = (PROGRESS, PREVIEW, SEGMENTATION, CLASSIFICATION, ERROR)
# A progress line's stages, in the order a photo passes them (OPS-8 D9; from admission since OPS-30 D7).
WAITING_TO_CANONICALIZE, CANONICALIZING, QUEUED, CROSSING, CLASSIFYING = (
    "waiting_to_canonicalize", "canonicalizing", "queued", "crossing", "classifying")
STAGES = (WAITING_TO_CANONICALIZE, CANONICALIZING, QUEUED, CROSSING, CLASSIFYING)
# The stages whose lines carry the photos ahead (OPS-8 D8, OPS-30 D7), each with its fewest: a queued photo with none
# ahead would be crossing, but the canonicalizer is held until its holder's preview is made, and the holder may have
# left the queue by then (answered, or its visitor gone), so a photo can wait for it with none ahead.
MIN_AHEAD = {WAITING_TO_CANONICALIZE: 0, QUEUED: 1}
# A progress line's keys, in the order the front writes them; ahead in MIN_AHEAD's stages only.
PROGRESS_KEYS = ("part", "stage", "ahead", "eta_s")
# The error outcomes (GLOSSARY.md "Error outcome"; ML-37 D26, OPS-30 D6): why an answer ends without a classification.
# Each is also a timeline's outcome (GLOSSARY.md "Outcome"), which the page records as its own.
OFFLINE, BUSY, FAILED, REFUSED = "offline", "busy", "failed", "refused"
ERROR_OUTCOMES = (OFFLINE, BUSY, FAILED, REFUSED)
# What progress_line_problems finds wrong with a progress line, each with what its caller needs to say so: the unknown
# keys (sorted), the latest stage before it (OUT_OF_ORDER) or the stage's fewest ahead (NO_AHEAD, AHEAD_OUT_OF_RANGE).
UNKNOWN_KEYS, UNKNOWN_STAGE, OUT_OF_ORDER = "unknown keys", "unknown stage", "out of order"
ETA_S, NO_AHEAD, AHEAD_OUT_OF_RANGE, AHEAD_WHERE_NONE = "eta_s", "no ahead", "ahead out of range", "ahead where none"
# What read_answer makes of a line that is not a JSON object, so that a check names it among the parts; the second is
# also progress_run_problems's for a line that is not an object.
NOT_JSON, NOT_AN_OBJECT = "not JSON", "not an object"
# What answer_problems finds wrong with a whole answer (OPS-33 D2), each with what its caller needs to say so: how many
# previews (PREVIEW_TWICE), or the front's progress lines' problems by their index (PROGRESS_LINES).
OUT_OF_PLACE, NO_PREVIEW, PREVIEW_TWICE = "parts out of place", "no preview", "preview more than once"
NO_PROGRESS, PROGRESS_LINES = "no progress line", "progress lines"


def read_answer(text: str) -> list[dict]:
    """An answer's text, one part per line, in order; a line that is not JSON is the part NOT_JSON and one that is
    JSON but not an object NOT_AN_OBJECT, so a check sees it where it came."""
    parts = []
    for line in text.splitlines():
        try:
            part = json.loads(line)
        except ValueError:
            part = {"part": NOT_JSON}
        parts.append(part if isinstance(part, dict) else {"part": NOT_AN_OBJECT})
    return parts


class LastPart(NamedTuple):
    """What an answer came to (OPS-33): its classification or its error line (`part`), and for an error its error
    outcome, always one of ERROR_OUTCOMES (None for a classification)."""
    part: dict
    error_outcome: str | None


def last_part(parts: list[dict]) -> LastPart | None:
    """The part `parts` (read_answer's) ends with: the first classification or error, nothing after it being the
    answer's; None if there is neither. An error line whose outcome is missing or not one of ERROR_OUTCOMES failed, as
    openapi says of the host's before OPS-33 (D1) and as the page reads it."""
    for part in parts:
        if part.get("part") == CLASSIFICATION:
            return LastPart(part, None)
        if part.get("part") == ERROR:
            outcome = part.get("outcome")
            return LastPart(part, outcome if isinstance(outcome, str) and outcome in ERROR_OUTCOMES else FAILED)
    return None


def fronts_preview(parts: list) -> dict | None:
    """The front's preview line in `parts`: the first part that is not a progress line, when it is the preview
    (OPS-30 D8: the progress lines start at admission and the preview goes out when it is made; a front from before
    OPS-30 sends it first); None when that part is anything else, or there is none. `parts` may be read_answer's or
    each line's JSON as it is (check-preview's, OPS-32 D8), where a line that is not an object is not the preview."""
    first = next((p for p in parts if not (isinstance(p, dict) and p.get("part") == PROGRESS)), None)
    return first if isinstance(first, dict) and first.get("part") == PREVIEW else None


def top1(parts: list[dict]) -> str | None:
    """The top-1 id of the classification `parts` (read_answer's) end with (last_part): its first ranked entry's id,
    as the host sent it. None if the answer ends otherwise (an error, or no last part), its ranking is empty or
    missing, or its first entry is not an object with an id. Each caller says what None means in its own words
    (OPS-32 D9)."""
    last = last_part(parts)
    if last is None or last.error_outcome is not None:
        return None
    ranked = last.part.get("ranked") or []
    return ranked[0].get("id") if isinstance(ranked, list) and ranked and isinstance(ranked[0], dict) else None


def progress_lines(told: str | None, stage: str, ahead: int, eta_s: int) -> list[dict]:
    """The progress lines to write when a photo at `stage`, with `ahead` photos ahead and `eta_s` the estimate, is told
    where it is, `told` being the stage it was told last (None before its first line). `ahead` goes in MIN_AHEAD's
    stages only (OPS-8 D8, OPS-30 D7). A photo's turn is told from crossing: one that would go from an earlier stage
    straight to classifying, its crossing over between two lines, is told crossing first (OPS-8 D9)."""
    stages = [CROSSING] if stage == CLASSIFYING and told not in (CROSSING, CLASSIFYING) else []
    return [{"part": PROGRESS, "stage": s, **({"ahead": ahead} if s in MIN_AHEAD else {}), "eta_s": eta_s}
            for s in [*stages, stage]]


def progress_line_problems(line: dict, stages: tuple[str, ...], after: str | None = None,
                           keys: tuple[str, ...] = PROGRESS_KEYS, max_ahead: int | None = None,
                           max_eta_s: int | None = None) -> dict[str, object]:
    """What is wrong with one progress line, in `stages` (STAGES, or an older timeline's), after a line at the stage
    `after` (None for the first): keys other than `keys`; a stage not in `stages`, which ends the check; a stage
    before `after`; eta_s not whole seconds from 1 (to `max_eta_s`, if given); and ahead given with, and only with,
    MIN_AHEAD's stages, a whole number from the stage's fewest (to `max_ahead`, if given). Each problem's kind, in that
    order, with its detail (see UNKNOWN_KEYS and the rest); none if the line is good. The caller says them in its own
    words (OPS-32 D9)."""
    problems: dict[str, object] = {}
    unknown = sorted(set(line) - set(keys))
    if unknown:
        problems[UNKNOWN_KEYS] = unknown
    stage = line.get("stage")
    if not isinstance(stage, str) or stage not in stages:
        problems[UNKNOWN_STAGE] = None
        return problems
    if after is not None and stages.index(stage) < stages.index(after):
        problems[OUT_OF_ORDER] = after
    if not _whole_from(line.get("eta_s"), 1, max_eta_s):
        problems[ETA_S] = None
    fewest = MIN_AHEAD.get(stage)
    if fewest is not None and "ahead" not in line:
        problems[NO_AHEAD] = fewest
    elif fewest is not None and not _whole_from(line["ahead"], fewest, max_ahead):
        problems[AHEAD_OUT_OF_RANGE] = fewest
    elif fewest is None and "ahead" in line:
        problems[AHEAD_WHERE_NONE] = None
    return problems


def progress_run_problems(lines: list, stages: tuple[str, ...], keys: tuple[str, ...] = PROGRESS_KEYS,
                          max_ahead: int | None = None, max_eta_s: int | None = None) -> dict[int, dict[str, object]]:
    """What is wrong with a run of progress lines, in order (OPS-33 D2): each line's progress_line_problems, with the
    same `stages`, `keys` and bounds, after the latest stage of the lines before it; a line that is not an object is
    NOT_AN_OBJECT. A line out of order, or at a stage not in `stages`, leaves the latest stage where it was. Only the
    lines with problems, by their index in `lines` from 0; none if the run is good."""
    problems: dict[int, dict[str, object]] = {}
    latest = None
    for i, line in enumerate(lines):
        if not isinstance(line, dict):
            problems[i] = {NOT_AN_OBJECT: None}
            continue
        found = progress_line_problems(line, stages, after=latest, keys=keys, max_ahead=max_ahead,
                                       max_eta_s=max_eta_s)
        if found:
            problems[i] = found
        if UNKNOWN_STAGE not in found:
            latest = line["stage"] if latest is None else max(latest, line["stage"], key=stages.index)
    return problems


def answer_problems(parts: list[dict], host: list[str], preview: bool, progress: bool) -> dict[str, object]:
    """What is wrong with an answer's `parts` (read_answer's), given the lines the release writes (OPS-33 D2): the
    front's first, its preview line when `preview` (ML-37 D15) and its progress lines when `progress` (it has the
    queue, OPS-8 D9), the preview among them wherever it was made (OPS-30 D3, D8; first, before OPS-30); then the
    host's, the parts `host` in order. Each problem's kind with its detail, every one found: OUT_OF_PLACE, the parts
    not the front's then the host's; NO_PREVIEW, or PREVIEW_TWICE with how many, among the front's lines; NO_PROGRESS,
    or PROGRESS_LINES, progress_run_problems of the front's progress lines (by their index among them). Empty if the
    answer is good. The caller says them in its own words (OPS-32 D9)."""
    names = [p.get("part") for p in parts]
    fronts = {*([PREVIEW] if preview else []), *([PROGRESS] if progress else [])}
    n = 0
    while n < len(names) and names[n] in fronts:
        n += 1
    problems: dict[str, object] = {}
    if names[n:] != list(host):
        problems[OUT_OF_PLACE] = None
    previews = names[:n].count(PREVIEW)
    if preview and previews == 0:
        problems[NO_PREVIEW] = None
    elif previews > 1:
        problems[PREVIEW_TWICE] = previews
    if progress:
        lines = [p for p in parts[:n] if p.get("part") == PROGRESS]
        run = progress_run_problems(lines, STAGES)
        if not lines:
            problems[NO_PROGRESS] = None
        elif run:
            problems[PROGRESS_LINES] = run
    return problems


def _whole_from(x, fewest: int, most: int | None) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= fewest and (most is None or x <= most)


def error_line(outcome: str, message: str) -> dict:
    """The line that ends an answer without a classification (ML-37 D26), the front's and the host's alike (OPS-33 D1,
    D3): `outcome`, one of ERROR_OUTCOMES, and what to say, its keys in the order the front writes them (R1). Refuses
    (ValueError) an outcome not one of the four, which last_part would read as FAILED."""
    if outcome not in ERROR_OUTCOMES:
        raise ValueError(f"not an error outcome: {outcome!r}")
    return {"part": ERROR, "outcome": outcome, "message": message}


def preview_line(jpeg: bytes) -> dict:
    """The front's preview line (ML-37 D15, D24; OPS-33 D3): the picture's JPEG bytes, base64 (ASCII), its keys in the
    order the front writes them (R1)."""
    return {"part": PREVIEW, "jpeg": base64.b64encode(jpeg).decode("ascii")}
