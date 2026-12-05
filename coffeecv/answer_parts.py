"""An answer's parts (ticket OPS-32, D1): the words /analyze's answer uses and the rules its lines follow, said once.

An answer (GLOSSARY.md "Answer") is what the front streams back for one admitted photo, from its admission to its
classification or its error: a sequence of parts, one JSON object per line (GLOSSARY.md "Part"). The front writes its
progress lines through progress_lines; --verify reads an answer through read_answer and checks it through check_parts;
the timeline's schema (coffeecv/timeline_schema.py) checks the progress lines a page kept through progress_line_problems,
with its own stage list for its version. Stdlib only: it ships to the front (webapp/deploy/release_manifest.py,
FRONT_CODE). The copies outside Python (the page's lists, openapi.json, llms.txt) are held to it by one test (OPS-32 D3).
"""
from __future__ import annotations

import json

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
# What read_answer makes of a line that is not a JSON object, so that a check names it among the parts.
NOT_JSON, NOT_AN_OBJECT = "not JSON", "not an object"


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


def latest_stage(after: str | None, stage: str, stages: tuple[str, ...]) -> str:
    """The latest stage so far, in `stages`, once a line at `stage` (in `stages`) follows the latest before it,
    `after` (None for the first): the next line's `after` for progress_line_problems."""
    return stage if after is None else max(after, stage, key=stages.index)


def check_parts(parts: list[dict], host: list[str], preview: bool, progress: bool) -> tuple[str, str, list[str]]:
    """An answer's parts as --verify checks them: the front's lines, then the host's lines `host`, in order. The
    front's are its preview line when `preview` (ML-37 D15) and, when it has the queue (`progress`, OPS-8 D9), its
    progress lines, the preview among them wherever it was made (OPS-30 D3, D8: from admission, so before the preview
    as well as after it; a front from before OPS-30 sends the preview first, which this reads too), exactly one.
    (got, want, failures): the parts in verify's words, each progress line as `progress`, and what is wrong. The
    verdicts and words are release_probe.check_parts's before OPS-32 (D8)."""
    names = [p.get("part") for p in parts]
    fronts = {*([PREVIEW] if preview else []), *([PROGRESS] if progress else [])}
    head = ("progress... with the preview among them" if preview and progress
            else "preview" if preview else "progress..." if progress else "")
    want = ", ".join([*([head] if head else []), *host])
    got = ", ".join(map(str, names))
    n = 0
    while n < len(names) and names[n] in fronts:
        n += 1
    if names[:n].count(PREVIEW) != (1 if preview else 0) or names[n:] != host:
        return got, want, [f"public /analyze parts: got '{got}', want '{want}'"]
    if not progress:
        return got, want, []
    lines = [p for p in parts[:n] if p.get("part") == PROGRESS]
    return got, want, [f"public /analyze progress: {f}" for f in _progress_failures(lines)]


def _progress_failures(lines: list[dict]) -> list[str]:
    """What is wrong with the front's progress lines (OPS-8 D9, D14), in verify's words: each line's problems, its
    order against the latest stage told before it. A photo with nothing ahead gets them too, from crossing, so a front
    with the queue sends at least one."""
    if not lines:
        return ["no progress line"]
    failures, last = [], None
    for i, line in enumerate(lines, 1):
        problems = progress_line_problems(line, STAGES, after=last)
        failures += [f"progress line {i}{_said(kind, detail, line.get('stage'))}" for kind, detail in problems.items()]
        if UNKNOWN_STAGE not in problems:
            last = latest_stage(last, line["stage"], STAGES)
    return failures


def _said(kind: str, detail, stage) -> str:
    """A progress line's problem in verify's words, after "progress line N"."""
    if kind == UNKNOWN_KEYS:
        return f" has unknown keys: {', '.join(detail)}"
    if kind == UNKNOWN_STAGE:
        return f"'s stage is not one of {', '.join(STAGES)}"
    if kind == OUT_OF_ORDER:
        return f"'s stage {stage} comes after {detail}"
    if kind == ETA_S:
        return "'s eta_s is not a whole number of seconds, at least 1"
    if kind in (NO_AHEAD, AHEAD_OUT_OF_RANGE):
        return f" is {stage} without ahead, a whole number at least {detail}"
    return f" has ahead while {stage}"   # AHEAD_WHERE_NONE


def _whole_from(x, fewest: int, most: int | None) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= fewest and (most is None or x <= most)
