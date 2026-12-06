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
exception that stops it; queue_check.top1; example_check.outcome; and deploy_webapp.sh's jq top-1 ("jq_top1", when jq
is installed). A timeline's is "ok" or its refusal. tests/test_answer_corpus.py holds the replay to the recording.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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
# deploy_webapp.sh's top-1 of the public answer (OPS-33 D4 moves it into answer_check.py).
JQ_TOP1 = 'map(select(.part == "classification"))[0].ranked[0].id // "-"'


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
    """What a function returns, or ["raises", the exception's type]: example_check.outcome stops on a line that is
    JSON but not an object."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        return ["raises", type(exc).__name__]


def answer_output(text: str, jq: str | None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer.ndjson"
        path.write_text(text)
        out = {"check_parts": {f"{host} {' '.join(flags)}".rstrip(): _run(
                   answer_check.check_parts_cli, path, host, "--preview" in flags, "--progress" in flags)
                   for host in HOSTS for flags in FLAGS},
               "check_preview": _run(answer_check.check_preview_cli, path),
               "queue_top1": _call(queue_check.top1, text),
               "example_outcome": _call(example_check.outcome, text)}
        if jq:
            run = subprocess.run([jq, "-rs", JQ_TOP1], input=text, capture_output=True, text=True)
            out["jq_top1"] = [run.returncode, run.stdout if run.returncode == 0 else ""]
    return out


def timeline_output(data: object, versions: list[int]) -> str:
    try:
        timeline_schema.check(data, None, versions=tuple(versions))
    except timeline_schema.Invalid as exc:
        return f"refused: {exc}"
    return "ok"


def replay(jq: bool = True) -> dict[str, dict]:
    """Every case's output now, by name."""
    jq_path = shutil.which("jq") if jq else None
    outputs = {row["name"]: answer_output(row["answer"], jq_path) for row in read_jsonl(ANSWERS)}
    outputs.update({row["name"]: {"check": timeline_output(row["timeline"], row["versions"])}
                    for row in read_jsonl(TIMELINES)})
    return outputs


def recorded() -> dict[str, dict]:
    return {row.pop("name"): row for row in read_jsonl(OUTPUTS)}


def changed(now: dict[str, dict], then: dict[str, dict]) -> list[str]:
    """The cases whose output differs, jq's left out where either side has none (jq not installed)."""
    names = []
    for name in sorted(set(now) | set(then)):
        a, b = dict(now.get(name, {})), dict(then.get(name, {}))
        if "jq_top1" not in a or "jq_top1" not in b:
            a.pop("jq_top1", None)
            b.pop("jq_top1", None)
        if a != b or name not in now or name not in then:
            names.append(name)
    return names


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
