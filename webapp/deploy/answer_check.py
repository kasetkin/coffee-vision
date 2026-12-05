"""--verify's checks of /analyze's answer through the domain (ticket OPS-32 D6, D7): its parts, and the front's preview.

    python webapp/deploy/answer_check.py check-parts ANSWER.ndjson --host "segmentation, classification" \
        [--preview] [--progress]                    # its parts in order, the front's progress lines well-formed
                                                    # (ML-37 D15, OPS-8 D9, D14)
    python webapp/deploy/answer_check.py check-preview ANSWER.ndjson
                                                    # the front's preview line (ML-37 D15)

ANSWER.ndjson is the answer verify's own photo got, as curl saved it. Each prints its lines in verify's own words, which
scripts/deploy_webapp.sh notes as they are, and exits 1 on any failure, which rolls a full deploy back. Deploy tooling,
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
    (got, want, failures): the parts in verify's words, each progress line as `progress`, and what is wrong. The
    verdicts and words are release_probe.check_parts's before OPS-32 (D8); the rules are the answer-parts module's."""
    names = [p.get("part") for p in parts]
    fronts = {*([answer_parts.PREVIEW] if preview else []), *([answer_parts.PROGRESS] if progress else [])}
    head = ("progress... with the preview among them" if preview and progress
            else "preview" if preview else "progress..." if progress else "")
    want = ", ".join([*([head] if head else []), *host])
    got = ", ".join(map(str, names))
    n = 0
    while n < len(names) and names[n] in fronts:
        n += 1
    if names[:n].count(answer_parts.PREVIEW) != (1 if preview else 0) or names[n:] != host:
        return got, want, [f"public /analyze parts: got '{got}', want '{want}'"]
    if not progress:
        return got, want, []
    lines = [p for p in parts[:n] if p.get("part") == answer_parts.PROGRESS]
    return got, want, [f"public /analyze progress: {f}" for f in _progress_failures(lines)]


def _progress_failures(lines: list[dict]) -> list[str]:
    """What is wrong with the front's progress lines (OPS-8 D9, D14), in verify's words: each line's problems, its
    order against the latest stage told before it. A photo with nothing ahead gets them too, from crossing, so a front
    with the queue sends at least one."""
    if not lines:
        return ["no progress line"]
    failures, last = [], None
    for i, line in enumerate(lines, 1):
        problems = answer_parts.progress_line_problems(line, answer_parts.STAGES, after=last)
        failures += [f"progress line {i}{_said(kind, detail, line.get('stage'))}" for kind, detail in problems.items()]
        if answer_parts.UNKNOWN_STAGE not in problems:
            last = answer_parts.latest_stage(last, line["stage"], answer_parts.STAGES)
    return failures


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
    same long side. Not its pixels: the expected answer is the host's, which has no picture. (summary, failures)."""
    from PIL import Image

    line = next((p for p in parts if p.get("part") != answer_parts.PROGRESS), None)
    if line is None or line.get("part") != answer_parts.PREVIEW:
        return "", ["the answer's first line after its progress lines is not the preview"]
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
    args = ap.parse_args()
    if args.cmd == "check-preview":
        check_preview_cli(args.answer)
    else:
        check_parts_cli(args.answer, args.host, args.preview, args.progress)


if __name__ == "__main__":
    main()
