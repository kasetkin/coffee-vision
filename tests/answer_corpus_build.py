"""Builds the corpus of recorded answers (ticket OPS-33 P1, D5) that tests/answer_corpus.py replays.

    COFFEECV_FAST_TESTS=1 python -m tests.answer_corpus_build    # writes answers.jsonl and timelines.jsonl
    python -m tests.answer_corpus --record                       # then records their outputs

Its answers: every one the tests below write or check (the front's, as its check service wrote them in its own tests,
and the deploy checks' inputs), a pre-OPS-30 front's, one from a front without the queue and one from before ML-37,
answers broken one way each, and seeded random ones. Its timelines: every one test_timeline_schema gives the schema,
and seeded random progress lists at versions 3 and 4. Every preview line's JPEG is replaced by one tiny synthetic JPEG,
so no photo is in the corpus. Rebuilding changes the corpus (the front's answers carry its timings): rebuild only to
add cases, and record the outputs from the code before the change being proved.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
sys.path.insert(0, str(REPO / "webapp" / "front"))
import answer_check  # noqa: E402
import check_service  # noqa: E402
import example_check  # noqa: E402
import queue_check  # noqa: E402

from coffeecv import answer_parts, timeline_schema  # noqa: E402
from tests.answer_corpus import ANSWERS, TIMELINES, write_jsonl  # noqa: E402

SOURCES = ("test_answer_parts", "test_answer_check", "test_queue_check", "test_example_check", "test_front_queue",
           "test_front_check_service")
RID = "0123456789abcdef0123456789abcdef"


def synthetic_jpeg() -> str:
    """The one preview every answer in the corpus carries: an 8 x 6 grey ramp, base64, 220 characters."""
    im = Image.new("L", (8, 6))
    im.putdata([x * 30 for _ in range(6) for x in range(8)])
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=50, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


JPEG = synthetic_jpeg()


def _is_image(b64) -> bool:
    try:
        data = base64.b64decode(b64, validate=True)
    except (ValueError, TypeError):
        return False
    return data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n"


def scrub(text: str) -> str:
    """`text` with every preview line's picture replaced by the synthetic JPEG; every other line as it was."""
    lines = []
    for line in text.split("\n"):
        try:
            part = json.loads(line)
        except ValueError:
            part = None
        if isinstance(part, dict) and part.get("part") == "preview" and _is_image(part.get("jpeg")):
            line = json.dumps({**part, "jpeg": JPEG})
        lines.append(line)
    return "\n".join(lines)


def text_of(parts) -> str:
    return "".join(json.dumps(p) + "\n" for p in parts)


class Recorder:
    def __init__(self):
        self.answers: dict[str, str] = {}      # text: source
        self.timelines: list[tuple[str, object, tuple]] = []
        self.source = ""

    def answer(self, text) -> None:
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
        if isinstance(text, str):
            self.answers.setdefault(scrub(text), self.source)

    def patches(self):
        rec = self
        read_answer, check_parts, check_preview = (answer_parts.read_answer, answer_check.check_parts,
                                                   answer_check.check_preview)
        top1, outcome, check, run = queue_check.top1, example_check.outcome, timeline_schema.check, __import__(
            "subprocess").run
        do_post = check_service.CheckHandler.do_POST

        def w_read_answer(text):
            rec.answer(text)
            return read_answer(text)

        def w_check_parts(parts, *a, **k):
            rec.answer(text_of(parts))
            return check_parts(parts, *a, **k)

        def w_check_preview(parts, *a, **k):
            rec.answer(text_of(parts))
            return check_preview(parts, *a, **k)

        def w_top1(text):
            rec.answer(text)
            return top1(text)

        def w_outcome(text):
            rec.answer(text)
            return outcome(text)

        def w_check(data, examples, versions=(timeline_schema.VERSION,)):
            rec.timelines.append((rec.source, copy.deepcopy(data), tuple(versions)))
            return check(data, examples, versions)

        def w_run(args, *a, **k):
            if isinstance(args, list) and any(str(x).endswith("answer_check.py") for x in args):
                i = next(i for i, x in enumerate(args) if str(x).endswith("answer_check.py"))
                path = Path(args[i + 2])
                if path.exists():
                    rec.answer(path.read_text())
            return run(args, *a, **k)

        def w_do_post(handler):
            tee = io.BytesIO()
            real = handler.wfile

            class Tee:
                def write(self, b):
                    tee.write(b)
                    return real.write(b)

                def __getattr__(self, name):
                    return getattr(real, name)

            handler.wfile = Tee()
            try:
                return do_post(handler)
            finally:
                head, _, body = tee.getvalue().partition(b"\r\n\r\n")
                if b"application/x-ndjson" in head and body:
                    rec.answer(body)

        return [mock.patch.object(answer_parts, "read_answer", w_read_answer),
                mock.patch.object(answer_check, "check_parts", w_check_parts),
                mock.patch.object(answer_check, "check_preview", w_check_preview),
                mock.patch.object(queue_check, "top1", w_top1),
                mock.patch.object(example_check, "outcome", w_outcome),
                mock.patch.object(timeline_schema, "check", w_check),
                mock.patch("subprocess.run", w_run),
                mock.patch.object(check_service.CheckHandler, "do_POST", w_do_post)]

    def run_tests(self, name: str) -> None:
        self.source = name
        patches = self.patches()
        for p in patches:
            p.start()
        try:
            suite = unittest.defaultTestLoader.loadTestsFromName(f"tests.{name}")
            unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
        finally:
            for p in reversed(patches):
                p.stop()


# The answers built by hand: a good one at each era, then each broken one way.
P, S, C = "progress", "segmentation", "classification"


def prog(stage, ahead=None, eta_s=5, **more) -> dict:
    return {"part": P, "stage": stage, **({"ahead": ahead} if ahead is not None else {}), "eta_s": eta_s, **more}


PREVIEW = {"part": "preview", "jpeg": JPEG}
SEG = {"part": S, "mask": None, "box": [0, 0, 8, 6]}
CLS = {"part": C, "verdict": "accepted", "ranked": [{"id": "kenya", "p": 0.8}, {"id": "peru", "p": 0.1}]}
NOW = [prog("waiting_to_canonicalize", 1, 20), prog("canonicalizing", eta_s=15), PREVIEW, prog("queued", 2, 12),
       prog("queued", 1, 8), prog("crossing", eta_s=4), prog("classifying", eta_s=3), SEG, CLS]


def by_hand() -> dict[str, str]:
    cases = {
        "now": NOW,
        "pre_ops30_front": [PREVIEW, prog("queued", 1, 9), prog("crossing", eta_s=4), prog("classifying", eta_s=3),
                            SEG, CLS],
        "front_without_queue": [PREVIEW, SEG, CLS],
        "pre_ml37_host": [{"part": "preview", "jpeg": JPEG, "mask": None, "box": [0, 0, 8, 6]}, CLS],
        "refused_ood": [*NOW[:-1], {"part": C, "verdict": "refused_ood", "ranked": []}],
        "refused_scale": [*NOW[:-1], {"part": C, "verdict": "refused_scale"}],
        "no_ranking": [*NOW[:-1], {"part": C, "verdict": "accepted", "ranked": []}],
        "rank_without_id": [*NOW[:-1], {"part": C, "verdict": "accepted", "ranked": [{"p": 1}]}],
    }
    for outcome in (*answer_parts.ERROR_OUTCOMES, "weird", None):
        line = {"part": "error", **({"outcome": outcome} if outcome else {}), "message": f"said {outcome}"}
        cases[f"error_{outcome}"] = [*NOW[:7], line]
        cases[f"error_{outcome}_no_message"] = [*NOW[:3], {k: v for k, v in line.items() if k != "message"}]
    cases["host_error_line"] = [*NOW[:7], {"part": "error", "message": "the classification failed"}]
    cases["error_then_classification"] = [*NOW[:7], {"part": "error", "outcome": "failed", "message": "x"}, CLS]
    # Broken: each part missing, doubled and moved.
    for i in range(len(NOW)):
        cases[f"drop_{i}"] = NOW[:i] + NOW[i + 1:]
        cases[f"double_{i}"] = NOW[:i + 1] + NOW[i:]
        if i + 1 < len(NOW):
            cases[f"swap_{i}"] = NOW[:i] + [NOW[i + 1], NOW[i]] + NOW[i + 2:]
    cases["preview_last"] = [*NOW[:2], *NOW[3:], PREVIEW]
    cases["no_progress"] = [PREVIEW, SEG, CLS]
    cases["nothing"] = []
    bad_lines = {
        "unknown_stage": prog("waiting"), "stage_not_string": {**prog("crossing"), "stage": 3},
        "no_stage": {"part": P, "eta_s": 4}, "unknown_keys": {**prog("crossing"), "note": "x", "b": 1},
        "eta_zero": prog("crossing", eta_s=0), "eta_float": prog("crossing", eta_s=2.5),
        "eta_bool": prog("crossing", eta_s=True), "no_eta": {"part": P, "stage": "crossing"},
        "queued_no_ahead": prog("queued"), "waiting_no_ahead": prog("waiting_to_canonicalize"),
        "queued_ahead_0": prog("queued", 0), "waiting_ahead_neg": prog("waiting_to_canonicalize", -1),
        "ahead_bool": {**prog("queued"), "ahead": True}, "ahead_float": {**prog("queued"), "ahead": 1.0},
        "crossing_ahead": prog("crossing", 1), "canonicalizing_ahead": prog("canonicalizing", 0),
        "back_to_queued": prog("queued", 1), "every_problem": {**prog("crossing", 1, 0), "note": "x"},
        "unknown_stage_keys": {"part": P, "stage": "x", "z": 1, "ahead": 0},
    }
    for name, line in bad_lines.items():
        cases[f"bad_{name}"] = [*NOW[:6], line, *NOW[6:]]
    raw = {
        "not_json": [*NOW[:3], "not json", *NOW[3:]], "array_line": [*NOW[:3], "[1, 2]", *NOW[3:]],
        "blank_line": [*NOW[:3], "", *NOW[3:]], "cut_line": [*NOW[:8], '{"part": "classif'],
        "number_line": [*NOW[:8], "7"], "no_part_key": [*NOW[:8], {"verdict": "accepted"}],
        "part_not_string": [*NOW[:8], {"part": 3}, CLS], "unknown_part": [*NOW[:8], {"part": "summary"}, CLS],
        "crlf": None,
    }
    answers = {name: text_of(parts) for name, parts in cases.items()}
    for name, parts in raw.items():
        if parts is not None:
            answers[f"raw_{name}"] = "".join((p if isinstance(p, str) else json.dumps(p)) + "\n" for p in parts)
    answers["raw_crlf"] = text_of(NOW).replace("\n", "\r\n")
    answers["raw_no_final_newline"] = text_of(NOW).rstrip("\n")
    return answers


def random_part(rng: random.Random):
    stage = rng.choice([*answer_parts.STAGES, "waiting"])
    kind = rng.random()
    if kind < 0.5:
        ahead = rng.choice([None, None, -1, 0, 1, 2, 5, True, 1.5])
        line = prog(stage, ahead, rng.choice([1, 3, 30, 0, 2.5, True]))
        if rng.random() < 0.05:
            line["note"] = 1
        return line
    if kind < 0.6:
        return PREVIEW
    if kind < 0.7:
        return SEG
    if kind < 0.8:
        return rng.choice([CLS, {"part": C, "verdict": "refused_ood", "ranked": []}, {"part": C, "verdict": "x"}])
    if kind < 0.87:
        outcome = rng.choice([*answer_parts.ERROR_OUTCOMES, None, "weird"])
        return {"part": "error", **({"outcome": outcome} if outcome else {}), "message": "m"}
    return rng.choice(["not json", "[1]", "", '{"part": 1}', '{"x": 1}'])


def random_answers(n: int, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    answers = {}
    for i in range(n):
        if rng.random() < 0.5:   # a good answer, then changed a little
            parts = [prog("waiting_to_canonicalize", rng.randint(0, 3), 9), prog("canonicalizing", eta_s=7)]
            parts += [prog("queued", a, 6) for a in range(rng.randint(0, 3), 0, -1)]
            parts += [prog("crossing", eta_s=3), prog("classifying", eta_s=2)]
            parts.insert(rng.randint(0, len(parts)), PREVIEW)
            parts += [SEG, CLS]
            for _ in range(rng.randint(0, 2)):
                j = rng.randrange(len(parts) + 1)
                if rng.random() < 0.5 and parts:
                    del parts[min(j, len(parts) - 1)]
                else:
                    parts.insert(j, random_part(rng))
        else:
            parts = [random_part(rng) for _ in range(rng.randint(0, 9))]
        answers[f"random_{i:03d}"] = "".join((p if isinstance(p, str) else json.dumps(p)) + "\n" for p in parts)
    return answers


def random_progress(rng: random.Random, version: int) -> list:
    stages = timeline_schema._STAGES[version]
    lines = []
    for _ in range(rng.randint(0, 8)):
        stage = rng.choice([*stages, *stages, "canonicalizing", "waiting", 4])
        line = {"stage": stage}
        if stage in answer_parts.MIN_AHEAD or rng.random() < 0.1:
            line["ahead"] = rng.choice([0, 1, 2, 100, 101, -1, True])
        line["eta_s"] = rng.choice([1, 30, 3600, 3601, 0, 1.5])
        line["at_ms"] = rng.choice([0, 500, 600_000, 600_001, -1])
        for key in rng.sample(list(line), k=1 if rng.random() < 0.1 else 0):
            del line[key]
        if rng.random() < 0.05:
            line["part"] = "progress"
        lines.append(line if rng.random() > 0.03 else rng.choice([[], "x", None]))
    return sorted(lines, key=lambda x: stages.index(x["stage"]) if isinstance(x, dict) and x.get("stage") in stages
                  else 0) if rng.random() < 0.6 else lines


def random_timelines(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        version = rng.choice([3, 4])
        progress = random_progress(rng, version)
        if rng.random() < 0.03:
            progress = progress * 3   # over MAX_PROGRESS
        timeline = {"v": version, "request_id": RID, "control": "camera", "outcome": "answered", "attempts": [],
                    "progress": progress}
        rows.append({"name": f"timeline_random_{i:03d}", "versions": [version], "timeline": timeline})
    return rows


def main() -> None:
    rec = Recorder()
    for name in (*SOURCES, "test_timeline_schema"):
        rec.run_tests(name)
    answers = [{"name": f"{source}_{i:03d}", "answer": text}
               for i, (text, source) in enumerate(rec.answers.items())]
    answers += [{"name": f"hand_{name}", "answer": text} for name, text in by_hand().items()]
    answers += [{"name": name, "answer": text} for name, text in random_answers(300, seed=33).items()]
    seen, timelines = set(), []
    for source, data, versions in rec.timelines:
        key = json.dumps([data, versions], sort_keys=True)
        if key not in seen:
            seen.add(key)
            timelines.append({"name": f"{source}_{len(timelines):03d}", "versions": list(versions),
                              "timeline": data})
    timelines += random_timelines(300, seed=33)
    write_jsonl(ANSWERS, answers)
    write_jsonl(TIMELINES, timelines)
    print(f"{len(answers)} answers ({len(rec.answers)} from the tests), {len(timelines)} timelines "
          f"({len(seen)} from the tests)")


if __name__ == "__main__":
    main()
