"""The corpus of recorded answers (ticket OPS-33 D5, R2): answers and kept progress lines, and what the deploy's checks
and the timeline's schema made of each, so that a change to how an answer is read is held to the same output.

    python -m tests.answer_corpus             # replays the corpus; prints each case whose output changed, exits 1 if any
    python -m tests.answer_corpus --record    # writes the current output as the recorded one

tests/fixtures/answer_corpus/ holds three files, one JSON object per line, built by tests/answer_corpus_build.py:

    answers.jsonl    {"name", "answer"}: an answer's text as the front or the host sent it, one part per line. Every
                     preview line carries the same tiny synthetic JPEG, so no photo is in it.
    timelines.jsonl  {"name", "versions", "timeline"}: what timeline_schema.check is given, at those versions.
    outputs.jsonl    {"name", ...}: each case's recorded output (replay's).

An answer's output is answer_check.py's check-parts, on the command line's path, for every host and flag pair
scripts/deploy_webapp.sh can pass ("<host> <flags>": [exit code, stdout]); its check-preview the same way, or the
exception that stops it; queue_check.top1; example_check.outcome, and example_check's verdict ("example_check": [exit
code, stdout] of its --verify check with the answer held to a bean photo's country and to the negative's refusal,
since the OPS-33 review); and the public answer's top-1 that deploy_webapp.sh
holds to the staged app's ("jq_top1": [exit code, stdout]): jq's until OPS-33 P2, answer_check.py top1's since (D4),
the key kept so that every other case's recording stands. A timeline's is "ok" or its refusal.
tests/test_answer_corpus.py holds the replay to the recording.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "tests" / "fixtures" / "answer_corpus"
ANSWERS, TIMELINES, OUTPUTS = CORPUS / "answers.jsonl", CORPUS / "timelines.jsonl", CORPUS / "outputs.jsonl"
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
import answer_check  # noqa: E402
import example_check  # noqa: E402
import queue_check  # noqa: E402

from coffeecv import timeline_schema  # noqa: E402

# The hosts and flags deploy_webapp.sh passes check-parts (--preview with a host from ML-37 on, --progress with a
# front with the queue), and the ones it does not, so that a looser or stricter check shows either way.
HOSTS = ("segmentation, classification", "preview, classification")
FLAGS = ((), ("--preview",), ("--progress",), ("--preview", "--progress"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _run(fn, *args) -> list:
    """[exit code, stdout] of a CLI function, or ["raises", the exception's type] if it stops on one."""
    out = io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(out):
            fn(*args)
    except SystemExit as exc:
        code = exc.code
    except Exception as exc:  # noqa: BLE001 -- check-preview stops on a line that is not JSON (OPS-32 D8)
        return ["raises", type(exc).__name__]
    return [code, re.sub(r" at 0x[0-9a-f]+", " at 0x...", out.getvalue())]   # an object's address in an error


def _call(fn, *args):
    """What a function returns, or ["raises", the exception's type]: example_check.outcome stopped on a line that is
    JSON but not an object until OPS-33 P2."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        return ["raises", type(exc).__name__]


# The examples example_check's verdict holds every answer to (OPS-16 D14): a bean photo's country, the one the
# corpus's good classification ranks first, and the negative's refusal.
EXAMPLES = ({"name": "bean", "country": "kenya"}, {"name": "negative", "country": None})


def example_check_output(module, text: str) -> list:
    """[exit code, stdout] of `module`'s (example_check's) --verify check, check(), with both EXAMPLES served as the
    release's files and answered `text`; ["raises", the exception's type] if it stops on one, which exits 1 and fails
    the deploy as a FAIL does (deploy_webapp.sh's examples_rc)."""
    def run() -> None:
        with mock.patch.object(module, "_examples", lambda *a: [dict(e) for e in EXAMPLES]), \
                mock.patch.object(module, "_request", lambda req: (200, b"jxl")), \
                mock.patch.object(module, "_git_show", lambda *a: b"jxl"), \
                mock.patch.object(module, "_post", lambda *a: (200, text.encode())):
            sys.exit(module.check("https://domain", "commit", REPO, lambda line: print(line)))
    return _run(run)


def answer_output(text: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer.ndjson"
        path.write_text(text)
        out = {"check_parts": {f"{host} {' '.join(flags)}".rstrip(): _run(
                   answer_check.check_parts_cli, path, host, "--preview" in flags, "--progress" in flags)
                   for host in HOSTS for flags in FLAGS},
               "check_preview": _run(answer_check.check_preview_cli, path),
               "queue_top1": _call(queue_check.top1, text),
               "example_outcome": _call(example_check.outcome, text),
               "example_check": example_check_output(example_check, text),
               "jq_top1": _run(answer_check.top1_cli, path)}
    return out


def timeline_output(data: object, versions: list[int]) -> str:
    try:
        timeline_schema.check(data, None, versions=tuple(versions))
    except timeline_schema.Invalid as exc:
        return f"refused: {exc}"
    return "ok"


def replay() -> dict[str, dict]:
    """Every case's output now, by name."""
    outputs = {row["name"]: answer_output(row["answer"]) for row in read_jsonl(ANSWERS)}
    outputs.update({row["name"]: {"check": timeline_output(row["timeline"], row["versions"])}
                    for row in read_jsonl(TIMELINES)})
    return outputs


def recorded() -> dict[str, dict]:
    return {row.pop("name"): row for row in read_jsonl(OUTPUTS)}


def changed(now: dict[str, dict], then: dict[str, dict]) -> list[str]:
    """The cases whose output differs."""
    return [name for name in sorted(set(now) | set(then)) if now.get(name) != then.get(name)]


def main() -> None:
    now = replay()
    if "--record" in sys.argv[1:]:
        write_jsonl(OUTPUTS, [{"name": name, **out} for name, out in now.items()])
        print(f"recorded {len(now)} cases in {OUTPUTS.relative_to(REPO)}")
        return
    then = recorded()
    diff = changed(now, then)
    for name in diff:
        print(f"changed: {name}\n  then: {json.dumps(then.get(name))}\n  now:  {json.dumps(now.get(name))}")
    print(f"{len(now)} cases, {len(diff)} changed")
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
