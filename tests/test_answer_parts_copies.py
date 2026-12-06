"""The copies of the answer's vocabulary outside Python agree with the answer-parts module (ticket OPS-32 P4, D3).
Plain unittest, stdlib only.

    python -m unittest tests.test_answer_parts_copies

coffeecv/answer_parts.py holds the answer's vocabulary (GLOSSARY.md "Answer", "Part", "Error outcome"). Three files
that are not Python keep copies of it, read by a browser or an agent: the page (webapp/static/index.html) its STAGES,
whose names are the module's after its own uploading, its TIMELINE_STAGES and its TIMELINE_MIN_AHEAD; openapi.json the
part names, the progress stage enum (and its description), the ahead rule, ErrorPart's outcomes and its keys; llms.txt
the stage names, the error line's keys and its outcomes. The error line's keys are the ones the module builds it with,
its outcome among them, since the front and the host both send one (OPS-33 D1). This one test holds every copy to the module, exactly, and a failure names the
file, the copy and the words that differ. The tests of what the copies do (the note's words, the page's timeline, the
agent files' routes and numbers) stay in test_page_queue, test_timeline_schema and test_agent_files.
"""
from __future__ import annotations

import json
import re
import unittest
from collections.abc import Iterable
from pathlib import Path

from coffeecv import answer_parts as ap

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "webapp" / "static"
INDEX, OPENAPI, LLMS = (STATIC / name for name in ("index.html", "openapi.json", "llms.txt"))
UPLOADING = "uploading"   # the page's own first stage, before the photo reaches the front (OPS-31 D1): page-only


def between(text: str, start: str, end: str, where: str) -> str:
    """The text of `where` after `start` and before the next `end`, or AssertionError naming what is missing."""
    if start not in text:
        raise AssertionError(f"{where}: no {start!r}")
    rest = text.split(start, 1)[1]
    if end not in rest:
        raise AssertionError(f"{where}: no {end!r} after {start!r}")
    return rest.split(end, 1)[0]


def page_copies() -> dict[str, object]:
    script = INDEX.read_text().split("<script>", 1)[1]
    where = INDEX.relative_to(REPO)
    stages = between(script, "const STAGES = [", "\n];", f"{where}")
    timeline = between(script, "const TIMELINE_STAGES = [", "]", f"{where}")
    min_ahead = between(script, "const TIMELINE_MIN_AHEAD = {", "}", f"{where}")
    return {"STAGES' names": re.findall(r"\{name: '([a-z_]+)'", stages),
            "TIMELINE_STAGES": re.findall(r"'([a-z_]+)'", timeline),
            "TIMELINE_MIN_AHEAD": {k: int(v) for k, v in re.findall(r"([a-z_]+): (\d+)", min_ahead)}}


def stated_min_ahead(description: str, minimum: int) -> dict[str, int]:
    """The ahead rule as openapi.json's ahead description states it: "Present only while <a>, <b> or <c>; at least N
    while <s>." Each stage named takes the schema's minimum unless a sentence gives it its own."""
    present = between(description, "Present only while ", ";", "openapi.json ProgressPart.ahead's description")
    rule = {stage: minimum for stage in re.findall(r"[a-z_]+", present) if stage != "or"}
    rule.update({stage: int(n) for n, stage in re.findall(r"at least (\d+) while ([a-z_]+)", description)})
    return rule


def openapi_copies() -> dict[str, object]:
    schemas = json.loads(OPENAPI.read_text())["components"]["schemas"]
    stage, ahead = schemas["ProgressPart"]["properties"]["stage"], schemas["ProgressPart"]["properties"]["ahead"]
    return {"the parts' consts": sorted(s["properties"]["part"]["const"] for s in schemas.values()
                                        if "part" in s.get("properties", {})),
            "ProgressPart.stage's enum": stage["enum"],
            "ProgressPart.stage's description": re.findall(r"([a-z_]+): ", stage["description"]),
            "ProgressPart.ahead's rule": stated_min_ahead(ahead["description"], ahead["minimum"]),
            "ErrorPart.outcome's enum": sorted(schemas["ErrorPart"]["properties"]["outcome"]["enum"]),
            "ErrorPart's keys": list(schemas["ErrorPart"]["properties"])}


def llms_copies() -> dict[str, object]:
    text = " ".join(LLMS.read_text().split())
    where = "llms.txt"
    stages = between(text, "`stage` goes in this order", "`ahead`", where)
    line = between(text, '`{"part": "error", ', "}`", where)   # the error line as it is shown
    error = between(text, '`{"part": "error", ' + line + "}`", " failed.", where)
    keys = {"part", "error", "message", "outcome"}   # the error line's keys and part name, beside its outcomes
    return {"the progress stages": re.findall(r'`"([a-z_]+)"`', stages),
            "the error line's keys": ["part", *re.findall(r'"([a-z_]+)": ', line)],
            "the error line's outcomes": sorted(set(re.findall(r'"([a-z_]+)"', error)) - keys)}


def differences(copy: object, module: object) -> str | None:
    """None when the copy is the module's; else the words in one and not the other, or the order they differ in."""
    if copy == module:
        return None
    if isinstance(copy, dict) and isinstance(module, dict):
        words = [f"{k}: {copy[k]} where the module has {module[k]}" for k in copy.keys() & module.keys()
                 if copy[k] != module[k]]
    else:
        words = []
    copy, module = list(copy), list(module)
    words += [f"{w!r} not in the module" for w in copy if w not in module]
    words += [f"no {w!r}" for w in module if w not in copy]
    return "; ".join(words) or f"in the order {copy}, the module's being {module}"


def disagreements(copies: Iterable[tuple[str, str, object, object]]) -> list[str]:
    return [f"webapp/static/{file}, {name}: {diff}" for file, name, copy, module in copies
            if (diff := differences(copy, module)) is not None]


class TheCopiesAreTheModules(unittest.TestCase):
    def test_every_copy_outside_python_is_the_answer_parts_modules(self):
        page, openapi, llms = page_copies(), openapi_copies(), llms_copies()
        stages = list(ap.STAGES)
        error_keys = list(ap.error_line(ap.FAILED, ""))   # as the front and the host send it (OPS-33 D1)
        found = disagreements([
            ("index.html", "STAGES' names", page["STAGES' names"], [UPLOADING, *stages]),
            ("index.html", "TIMELINE_STAGES", page["TIMELINE_STAGES"], stages),
            ("index.html", "TIMELINE_MIN_AHEAD", page["TIMELINE_MIN_AHEAD"], ap.MIN_AHEAD),
            ("openapi.json", "the parts' consts", openapi["the parts' consts"], sorted(ap.PARTS)),
            ("openapi.json", "ProgressPart.stage's enum", openapi["ProgressPart.stage's enum"], stages),
            ("openapi.json", "ProgressPart.stage's description", openapi["ProgressPart.stage's description"], stages),
            ("openapi.json", "ProgressPart.ahead's rule", openapi["ProgressPart.ahead's rule"], ap.MIN_AHEAD),
            ("openapi.json", "ErrorPart.outcome's enum", openapi["ErrorPart.outcome's enum"], sorted(ap.ERROR_OUTCOMES)),
            ("openapi.json", "ErrorPart's keys", openapi["ErrorPart's keys"], error_keys),
            ("llms.txt", "the progress stages", llms["the progress stages"], stages),
            ("llms.txt", "the error line's keys", llms["the error line's keys"], error_keys),
            ("llms.txt", "the error line's outcomes", llms["the error line's outcomes"], sorted(ap.ERROR_OUTCOMES)),
        ])
        if found:
            self.fail("the copies outside Python that differ from coffeecv/answer_parts.py:\n" + "\n".join(found))


class TheComparison(unittest.TestCase):
    """The comparison names the words that differ, so a failure says what to edit."""

    def test_a_renamed_word_is_named_both_ways(self):
        self.assertEqual(differences(["a", "queue"], ["a", "queued"]), "'queue' not in the module; no 'queued'")

    def test_the_same_words_in_another_order(self):
        self.assertEqual(differences(["b", "a"], ["a", "b"]), "in the order ['b', 'a'], the module's being ['a', 'b']")

    def test_a_fewest_that_differs(self):
        self.assertEqual(differences({"queued": 0}, {"queued": 1}), "queued: 0 where the module has 1")

    def test_the_ahead_rule_as_openapi_states_it(self):
        self.assertEqual(stated_min_ahead("X. Present only while a or b_c; at least 1 while b_c.", 0),
                         {"a": 0, "b_c": 1})


if __name__ == "__main__":
    unittest.main()
