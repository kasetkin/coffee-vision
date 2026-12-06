"""--verify's checks of /analyze's answer through the domain (ticket OPS-32 D6, D7): its parts, and the front's preview.

    python webapp/deploy/answer_check.py check-parts ANSWER.ndjson --host "segmentation, classification" \
        [--preview] [--progress]                    # its parts in order, the front's progress lines well-formed
                                                    # (ML-37 D15, OPS-8 D9, D14)
    python webapp/deploy/answer_check.py check-preview ANSWER.ndjson
                                                    # the front's preview line (ML-37 D15)
    python webapp/deploy/answer_check.py top1 ANSWER.ndjson
                                                    # its top-1, or "-" (OPS-33 D4)

ANSWER.ndjson is the answer verify's own photo got, as curl saved it. The checks print their lines in verify's own
words, which scripts/deploy_webapp.sh notes as they are, and exit 1 on any failure, which rolls a full deploy back;
top1 prints what the answer came to, which deploy_webapp.sh holds to the staged app's (once a jq line). Deploy tooling,
never in a release: it runs on the deploying machine, with the deploying tree's coffeecv, whose answer-parts module
(coffeecv/answer_parts.py) reads the answer and holds its words and rules; verify's words for what is wrong are
this script's (OPS-32 D9). check-preview needs Pillow and numpy as well, and reads the segmentation's mask with
release_probe.py's decoder.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo's root: coffeecv/, as check_service.py's
from coffeecv import answer_parts  # noqa: E402
from release_probe import mask_pixels  # noqa: E402  (beside this script, on the path as its directory)


def check_parts(parts: list[dict], host: list[str], preview: bool, progress: bool) -> tuple[str, str, list[str]]:
    """An answer's parts as --verify checks them: the front's lines, then the host's lines `host`, in order. The
    front's are its preview line when `preview` (ML-37 D15) and, when it has the queue (`progress`, OPS-8 D9), its
    progress lines, the preview among them wherever it was made (OPS-30 D3, D8: from admission, so before the preview
    as well as after it; a front from before OPS-30 sends the preview first, which this reads too), exactly one.
    (got, want, failures): the parts in verify's words, each progress line as `progress`, and what is wrong: the
    parts, if they are wrong, else each progress line's problems. The verdicts and words are release_probe.check_parts's
    before OPS-32 (D8); the rules are the answer-parts module's check of a whole answer (OPS-33 D2)."""
    head = ("progress... with the preview among them" if preview and progress
            else "preview" if preview else "progress..." if progress else "")
    want = ", ".join([*([head] if head else []), *host])
    got = ", ".join(str(p.get("part")) for p in parts)
    problems = answer_parts.answer_problems(parts, host, preview, progress)
    if problems.keys() & {answer_parts.OUT_OF_PLACE, answer_parts.NO_PREVIEW, answer_parts.PREVIEW_TWICE}:
        return got, want, [f"public /analyze parts: got '{got}', want '{want}'"]
    lines = [p for p in parts if p.get("part") == answer_parts.PROGRESS]   # the front's, its parts being in place
    return got, want, [f"public /analyze progress: {f}" for f in _progress_failures(problems, lines)]


def _progress_failures(problems: dict[str, object], lines: list[dict]) -> list[str]:
    """What answer_problems found wrong with the front's progress lines `lines` (OPS-8 D9, D14), in verify's words:
    none sent (a photo with nothing ahead gets them too, from crossing), or each line's problems."""
    if answer_parts.NO_PROGRESS in problems:
        return ["no progress line"]
    return [f"progress line {i + 1}{_said(kind, detail, lines[i].get('stage'))}"
            for i, found in problems.get(answer_parts.PROGRESS_LINES, {}).items()
            for kind, detail in found.items()]


def _said(kind: str, detail, stage) -> str:
    """A progress line's problem in verify's words, after "progress line N"."""
    if kind == answer_parts.UNKNOWN_KEYS:
        return f" has unknown keys: {', '.join(detail)}"
    if kind == answer_parts.UNKNOWN_STAGE:
        return f"'s stage is not one of {', '.join(answer_parts.STAGES)}"
    if kind == answer_parts.OUT_OF_ORDER:
        return f"'s stage {stage} comes after {detail}"
    if kind == answer_parts.ETA_S:
        return "'s eta_s is not a whole number of seconds, at least 1"
    if kind in (answer_parts.NO_AHEAD, answer_parts.AHEAD_OUT_OF_RANGE):
        return f" is {stage} without ahead, a whole number at least {detail}"
    return f" has ahead while {stage}"   # AHEAD_WHERE_NONE


def check_preview(parts: list[dict]) -> tuple[str, list[str]]:
    """The front's preview line in an answer through the domain (ML-37 D15, D24): its first line after the front's
    progress lines (OPS-30 D8: they start at admission, and the preview goes out when it is made; a front from before
    OPS-30 sends it first), so before the host's lines, a JPEG, at most 1024 px on its long side, and, when the
    segmentation has a mask, the mask's size to the pixel, since the host scaled the mask from the same photo to the
    same long side. Not its pixels: the expected answer is the host's, which has no picture. Its place is the
    answer-parts module's: among the front's lines (OPS-33 D2), which open the answer. (summary, failures)."""
    from PIL import Image

    read = [p if isinstance(p, dict) else {"part": answer_parts.NOT_AN_OBJECT} for p in parts]   # as read_answer
    if answer_parts.NO_PREVIEW in answer_parts.answer_problems(read, [], preview=True, progress=True):   # no host asked
        return "", ["the answer's first line after its progress lines is not the preview"]
    line = next(p for p in parts if p.get("part") == answer_parts.PREVIEW)
    data = base64.b64decode(line.get("jpeg") or "")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:
        return "", [f"the preview does not decode: {type(exc).__name__}: {exc}"]
    summary = f"{im.size[0]} x {im.size[1]} {im.format}, {len(data)} bytes"
    if im.format != "JPEG":
        return summary, [f"the preview is a {im.format}, not a JPEG"]
    if max(im.size) > 1024:
        return summary, [f"the preview's long side is {max(im.size)} > 1024"]
    seg = next((p for p in parts if p.get("part") == answer_parts.SEGMENTATION), None)
    if seg is None or not seg.get("mask"):
        return summary, []
    mask = mask_pixels(seg["mask"])
    mask_size = (mask.shape[1], mask.shape[0])
    if mask_size != im.size:
        return summary, [f"the preview is {im.size[0]} x {im.size[1]}, the mask {mask_size[0]} x {mask_size[1]}"]
    return summary + ", the mask's size", []


def check_preview_cli(answer_file: Path) -> None:
    """--verify's check of the preview line through the domain: `answer_file` is /analyze's answer, one line each. Its
    lines are read as before OPS-32 (D8): a blank one is skipped, and one that is not JSON stops the check."""
    parts = [json.loads(line) for line in answer_file.read_text().splitlines() if line.strip()]
    summary, failures = check_preview(parts)
    print(f"preview: {summary}")
    for f in failures:
        print(f"FAIL: {f}")
    if failures:
        raise SystemExit(1)


def check_parts_cli(answer_file: Path, host: str, preview: bool, progress: bool) -> None:
    """--verify's check of the parts through the domain, in verify's own words; exits 1 on a failure."""
    parts = answer_parts.read_answer(answer_file.read_text())
    got, _, failures = check_parts(parts, [h for h in host.split(", ") if h], preview, progress)
    if not failures:
        print(f"ok    public /analyze parts: {got}")
        stages = [p["stage"] + (f" {p['ahead']}" if "ahead" in p else "")
                  for p in parts if p.get("part") == answer_parts.PROGRESS]
        if progress:
            print(f"ok    public /analyze progress: {', '.join(stages)}")
    for f in failures:
        print(f"FAIL  {f}")
    if failures:
        raise SystemExit(1)


def top1(parts: list[dict]) -> str:
    """What an answer came to, as verify holds it to the staged app's (OPS-33 D4): its classification's top-1, or "-"
    without one (no ranking, an error, or no last part), its last part read by the answer-parts module."""
    last = answer_parts.last_part(parts)
    if last is None or last.error_outcome is not None:
        return "-"
    ranked = last.part.get("ranked") or []
    top = ranked[0].get("id") if ranked else None
    return "-" if top is None else str(top)


def top1_cli(answer_file: Path) -> None:
    """The top-1 of `answer_file`, /analyze's answer, for deploy_webapp.sh to hold to the staged app's; a line that is
    not a JSON object is read past, as the module reads it."""
    print(top1(answer_parts.read_answer(answer_file.read_text())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-preview", help="the front's preview line in an /analyze answer (ML-37 D15)")
    p.add_argument("answer", type=Path)
    p = sub.add_parser("check-parts", help="an /analyze answer's parts through the domain (ML-37 D15, OPS-8 D9)")
    p.add_argument("answer", type=Path)
    p.add_argument("--host", required=True, help="the host's lines, in order, joined by ', '")
    p.add_argument("--preview", action="store_true", help="the front sends its preview line before the host's")
    p.add_argument("--progress", action="store_true",
                   help="the front has the queue: progress lines, the preview among them")
    p = sub.add_parser("top1", help="an /analyze answer's top-1, or - without one (OPS-33 D4)")
    p.add_argument("answer", type=Path)
    args = ap.parse_args()
    if args.cmd == "top1":
        top1_cli(args.answer)
    elif args.cmd == "check-preview":
        check_preview_cli(args.answer)
    else:
        check_parts_cli(args.answer, args.host, args.preview, args.progress)


if __name__ == "__main__":
    main()
