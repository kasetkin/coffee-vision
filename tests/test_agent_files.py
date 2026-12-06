"""The files that describe the web service to agents match the app and the release. Plain unittest, stdlib only.

    python -m unittest tests.test_agent_files

webapp/static/llms.txt, openapi.json and .well-known/ard.json describe POST /analyze and GET /queue for LLM agents
(webapp/README.md, "For agents"). Nothing in the app reads them, so nothing else fails when they drift: this checks
their form fields, routes and verdicts against webapp/app.py's and the front's source, that no part is written there
with its name spelled out rather than taken from coffeecv/answer_parts.py (OPS-33), the queue's numbers (and
webapp/README.md's and docs/agents/deploy.md's) against webapp/serving.toml, every URL in them against what the release
serves, and that every static file ships in the release.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "webapp" / "static"
APP_SRC = (REPO / "webapp" / "app.py").read_text()
sys.path.insert(0, str(REPO / "webapp" / "deploy"))
from release_manifest import front_manifest  # noqa: E402

sys.path.insert(0, str(REPO / "webapp" / "front"))
import check_service  # noqa: E402
import photo_queue  # noqa: E402

sys.path.insert(0, str(REPO))
from webapp import serving  # noqa: E402

LLMS = (STATIC / "llms.txt").read_text()
OPENAPI = json.loads((STATIC / "openapi.json").read_text())
ARD = json.loads((STATIC / ".well-known" / "ard.json").read_text())
INDEX = (STATIC / "index.html").read_text()
# Paths nginx answers that are not files under webapp/static (the front's site, ticket OPS-15 P3).
NON_FILE_PATHS = {"/", "/analyze", "/queue"}
SERVING = serving.load()
FRONT_SITE = (REPO / "webapp/deploy/coffee-cv-front.nginx.conf.template").read_text()


def app_routes() -> dict[str, set[str]]:
    routes: dict[str, set[str]] = {}
    for method, path in re.findall(r'@app\.(get|post|put|patch|delete)\("([^"]+)"', APP_SRC):
        routes.setdefault(path, set()).add(method)
    return routes


def front_routes() -> dict[str, set[str]]:
    """The public paths the front's check service answers itself, beside the app's: GET /queue (ticket OPS-8 D16)."""
    src = Path(check_service.__file__).read_text()
    do_get = src[src.index("    def do_GET("):]
    do_get = do_get[:do_get.index("\n    def ", 1)]
    return {path: {"get"} for path in re.findall(r'if path == "(/[a-z]+)":', do_get)}


def spelled_parts(src: str) -> list[tuple[int, str]]:
    """Each part `src` writes with its name spelled out: a dict whose "part" is a string literal, by its line."""
    return [(node.lineno, value.value) for node in ast.walk(ast.parse(src)) if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == "part"
            and isinstance(value, ast.Constant) and isinstance(value.value, str)]


def site_host() -> str:
    """The publisher every ARD identifier names: the site's host name."""
    return ARD["entries"][0]["identifier"].split(":")[2]


class AgentFilesMatchApp(unittest.TestCase):
    def test_openapi_routes_are_the_apps(self):
        documented = {path: {m for m in ops if m in {"get", "post", "put", "patch", "delete"}}
                      for path, ops in OPENAPI["paths"].items()}
        self.assertEqual(documented, app_routes() | front_routes())
        self.assertEqual(front_routes(), {"/queue": {"get"}})

    def test_form_fields_are_the_ones_analyze_reads(self):
        read = set(re.findall(r'request\.(?:files|form)\.get\("([^"]+)"\)', APP_SRC))
        schema = OPENAPI["paths"]["/analyze"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        self.assertEqual(set(schema["properties"]), read)
        self.assertEqual(schema["required"], re.findall(r'request\.files\.get\("([^"]+)"\)', APP_SRC))
        for field in read:
            self.assertIn(f"`{field}`", LLMS, f"llms.txt does not describe the form field {field}")

    def test_verdicts_are_the_apps(self):
        # openapi.json's part names, ErrorPart's outcomes and keys, and llms.txt's error line, are held to
        # coffeecv/answer_parts.py by tests/test_answer_parts_copies.py (OPS-32 D3), and every part the front and the
        # host write takes its name from the module (test_no_part_is_spelled_where_it_is_written, OPS-33).
        schemas = OPENAPI["components"]["schemas"]
        verdicts = set(re.findall(r'"verdict": "([a-z_]+)"', APP_SRC)) | set(re.findall(r'\["verdict"\] = "([a-z_]+)"',
                                                                                        APP_SRC))
        self.assertEqual(set(schemas["ClassificationPart"]["properties"]["verdict"]["enum"]), verdicts)
        for verdict in verdicts:
            self.assertIn(f"`{verdict}`", LLMS, f"llms.txt does not describe the verdict {verdict}")

    def test_no_part_is_spelled_where_it_is_written(self):
        # Ticket OPS-33: a part the front or the host writes is built by coffeecv/answer_parts.py, or takes its name
        # from it, so a part named in the module is named once. release_probe.py keeps its own (OPS-32 D6).
        spelled = [f"{path.relative_to(REPO)}:{line} {name!r}" for path in sorted((REPO / "webapp").rglob("*.py"))
                   if path.name != "release_probe.py" for line, name in spelled_parts(path.read_text())]
        self.assertEqual(spelled, [])


class AgentFilesAndPageStateTheFrontsAnswers(unittest.TestCase):
    """The front refuses before the inference host sees a photo (ticket OPS-15): its cap and its offline answer are
    what the page and the agent files must state, not the app's 20 MB, which only the inference host keeps (D15)."""

    LIMIT_MB = check_service.MAX_UPLOAD_BYTES // 2**20

    def test_every_size_limit_stated_is_the_fronts(self):
        for name, text in (("llms.txt", LLMS), ("openapi.json", json.dumps(OPENAPI))):
            with self.subTest(file=name):
                limits = set(re.findall(r"(\d+) MB", text))
                self.assertEqual(limits, {str(self.LIMIT_MB)}, f"{name} states a limit other than the front's")

    def test_the_pages_limit_is_the_fronts(self):
        m = re.search(r"const MAX_UPLOAD_BYTES = (\d+) \* 1024 \* 1024;", INDEX)
        self.assertIsNotNone(m, "index.html has no MAX_UPLOAD_BYTES constant")
        self.assertEqual(int(m[1]) * 2**20, check_service.MAX_UPLOAD_BYTES)

    def test_the_page_knows_the_unreadable_refusal(self):   # ticket OPS-20 D6: it opens the format list
        m = re.search(r"const UNREADABLE_ERROR = '([^']+)';", INDEX)
        self.assertIsNotNone(m, "index.html has no UNREADABLE_ERROR constant")
        front_src = (REPO / "webapp" / "front" / "check_service.py").read_text()
        for where, src, count in (("the front", front_src, 2), ("the app", APP_SRC, 1)):
            with self.subTest(where=where):
                self.assertEqual(src.count(f'f"{m[1]}: {{'), count)
                self.assertEqual(src.count("could not read this as an image"), count)

    def test_the_page_and_the_agent_files_know_offline_from_busy(self):
        offline = check_service.MESSAGES[check_service.OFFLINE]
        self.assertIn(f"const OFFLINE_ERROR = '{offline}';", INDEX)
        self.assertIn(f'{{"error": "{offline}"}}', LLMS)
        responses = OPENAPI["paths"]["/analyze"]["post"]["responses"]
        self.assertIn(offline, json.dumps(responses["503"]))
        self.assertIn("busy", json.dumps(responses["503"]))
        self.assertEqual(responses["413"]["content"]["application/json"]["schema"],
                         {"$ref": "#/components/schemas/Error"})


class AgentFilesStateTheQueue(unittest.TestCase):
    """Ticket OPS-8 D3: API callers wait in the front's queue too, so the agent files document the progress line, the
    full queue's 503 with Retry-After and GET /queue, with the numbers webapp/serving.toml holds (ADR 0045)."""

    def test_the_progress_part_is_the_queues(self):
        part = OPENAPI["components"]["schemas"]["ProgressPart"]
        # Its stage enum and ahead rule, and llms.txt's stages, are held to coffeecv/answer_parts.py by
        # tests/test_answer_parts_copies.py (OPS-32 D3).
        self.assertEqual(set(part["required"]), {"part", "stage", "eta_s"})
        self.assertEqual(set(part["properties"]), {"part", "stage", "ahead", "eta_s"})
        lines = OPENAPI["paths"]["/analyze"]["post"]["responses"]["200"]["content"]["application/x-ndjson"]
        self.assertIn({"$ref": "#/components/schemas/ProgressPart"}, lines["schema"]["oneOf"])
        self.assertIn('{"part": "progress"', LLMS)
        every = f"at least every {SERVING['queue']['heartbeat_s']} s"
        for name, text in (("openapi.json", json.dumps(part)), ("llms.txt", " ".join(LLMS.split()))):
            with self.subTest(file=name):
                self.assertIn(every, text, f"{name} does not state the heartbeat, [queue] heartbeat_s")

    def test_get_queue_answers_the_queues_keys(self):
        keys = set(photo_queue.Queue(places=2, window=3, retry_s=(1, 2)).status())
        get = OPENAPI["paths"]["/queue"]["get"]
        ref = get["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
        schema = OPENAPI["components"]["schemas"][ref.removeprefix("#/components/schemas/")]
        self.assertEqual(set(schema["properties"]), keys)
        self.assertEqual(set(schema["required"]), keys)
        self.assertIn("`GET /queue`", LLMS)
        for key in keys:
            self.assertIn(f"`{key}`", LLMS, f"llms.txt does not describe GET /queue's {key}")
        bounds = f"between {SERVING['queue']['retry_s_min']} and {SERVING['queue']['retry_s_max']} s"
        for name, text in (("openapi.json", json.dumps(schema["properties"]["retry_s"])),
                           ("llms.txt", " ".join(LLMS.split()))):
            with self.subTest(file=name):
                self.assertIn(bounds, text, f"{name} does not state retry_s's bounds, [queue] retry_s_min and _max")

    def test_get_queues_refusals_are_the_fronts(self):
        responses = OPENAPI["paths"]["/queue"]["get"]["responses"]
        self.assertEqual(set(responses), {"200", "405", "429", "503"})
        self.assertIn("""return 405 '{"error": "use GET /queue"}';""", FRONT_SITE)
        self.assertIn("use GET /queue", json.dumps(responses["405"]))
        self.assertIn("""return 429 '{"error": "the queue was asked too often;""", FRONT_SITE)
        self.assertIn("Retry-After", responses["429"]["headers"])
        retry_max = SERVING["queue"]["retry_s_max"]
        for name, text in (("openapi.json", json.dumps(responses["429"])), ("llms.txt", " ".join(LLMS.split()))):
            with self.subTest(file=name):
                self.assertIn(f"{retry_max} s", text, f"{name} does not state the 429's wait, retry_s_max")
        self.assertIn(check_service.MESSAGES[check_service.OFFLINE], json.dumps(responses["503"]))
        rate = f"about {SERVING['front']['queue_rate_per_s']} a second"
        for name, text in (("openapi.json", OPENAPI["paths"]["/queue"]["get"]["description"]),
                           ("llms.txt", " ".join(LLMS.split()))):
            with self.subTest(file=name):
                self.assertIn(rate, text, f"{name} does not state GET /queue's rate, [front] queue_rate_per_s")

    def test_a_full_queues_503_carries_retry_after(self):
        busy = OPENAPI["paths"]["/analyze"]["post"]["responses"]["503"]
        self.assertIn("Retry-After", busy["headers"])
        self.assertIn("`Retry-After`", LLMS)

    def test_the_places_stated_are_the_files(self):
        places = SERVING["queue"]["places"]
        for name, text in (("llms.txt", " ".join(LLMS.split())), ("openapi.json", json.dumps(OPENAPI))):
            with self.subTest(file=name):
                self.assertEqual(set(re.findall(r"up to (\d+) photos", text)), {str(places)})

    def test_the_readme_and_the_deploy_runbook_state_the_files_numbers(self):
        """webapp/README.md and docs/agents/deploy.md state the queue's numbers in prose; serving.toml holds them."""
        queue, front = SERVING["queue"], SERVING["front"]
        readme = " ".join((REPO / "webapp" / "README.md").read_text().split())
        deploy = " ".join((REPO / "docs" / "agents" / "deploy.md").read_text().split())
        for phrase in (f"the queue's places ({queue['places']})", f"on every change and every {queue['heartbeat_s']} s",
                       f"the last {queue['median_window']} photos'", f"places + 2 ({queue['places'] + 2})",
                       f"({front['queue_rate_per_s']} a second, burst {front['queue_burst']})"):
            with self.subTest(file="README.md", phrase=phrase):
                self.assertTrue(phrase in readme, f"webapp/README.md does not say {phrase!r} (serving.toml)")
        for phrase in (f"holds up to {queue['places']} photos", f"places + 2 ({queue['places'] + 2})",
                       f"up to {queue['stop_drain_s']} s"):
            with self.subTest(file="deploy.md", phrase=phrase):
                self.assertTrue(phrase in deploy, f"docs/agents/deploy.md does not say {phrase!r}")

    def test_no_file_still_says_one_photo_at_a_time(self):
        readme = (REPO / "webapp" / "README.md").read_text()
        for name, text in (("llms.txt", LLMS), ("openapi.json", json.dumps(OPENAPI)), ("README.md", readme)):
            with self.subTest(file=name):
                text = " ".join(text.split()).lower()
                self.assertNotIn("wait about 10 s and retry", text)
                self.assertNotIn("never send photos in parallel", text)
                self.assertNotIn("do not send photos in parallel", text)


class ThePageAndTheAgentFilesSayWhatIsLogged(unittest.TestCase):
    """Ticket OPS-3 D15: one line on the page and the same in llms.txt, naming what the logs hold as built."""

    def page_line(self) -> str:
        found = re.search(r'<p id="logged-note"[^>]*>(.*?)</p>', INDEX, re.S)
        self.assertIsNotNone(found, "the page has no #logged-note")
        return " ".join(found[1].split())

    def test_the_page_and_llms_txt_say_the_same(self):
        prose = " ".join(line.removeprefix(">").strip() for line in LLMS.splitlines())
        self.assertIn(self.page_line(), prose)

    def test_it_names_what_is_logged_as_built(self):
        line = self.page_line()
        self.assertTrue(line.startswith("We log ") and line.endswith(", not the photo."), line)
        front_site = (REPO / "webapp/deploy/coffee-cv-front.nginx.conf.template").read_text()
        service = (REPO / "webapp/front/check_service.py").read_text()
        for words, built in (("file name", "filename=filename[:FILENAME_CAP]" in service),
                             ("type", 'self.record["format"] = fmt' in service),
                             ("size", "bytes=size" in service),
                             ("how it was picked", "const TIMELINE_CONTROLS" in INDEX),
                             ("how long each step took", "navigator.sendBeacon('/timeline'" in INDEX),
                             ("the browser's name", '"$http_user_agent"' in front_site),
                             ("the page that linked here", '"$http_referer"' in front_site)):
            with self.subTest(words):
                self.assertIn(words, line)
                self.assertTrue(built, f"the page says it logs {words}, and nothing does")


class AgentFilesAreWellFormed(unittest.TestCase):
    def test_llms_txt_is_ascii_markdown_with_an_h1_and_links(self):
        # nginx serves .txt as text/plain with no charset, so a non-ASCII byte could be misread.
        self.assertTrue(LLMS.isascii())
        self.assertTrue(LLMS.startswith("# "))
        self.assertGreater(len(re.findall(r"\[[^\]]+\]\(https://[^)]+\)", LLMS)), 0)

    def test_ard_entries_have_the_specs_required_fields(self):
        # ARD v0.91 (github.com/ards-project/ard-spec, spec/schemas/ard-entry.schema.json): identifier, displayName and
        # type are required, and exactly one of url or data; 2-5 representativeQueries are recommended.
        ids = []
        for entry in ARD["entries"]:
            with self.subTest(entry=entry.get("identifier")):
                self.assertRegex(entry["identifier"], rf"^urn:air:{re.escape(site_host())}(:[a-zA-Z0-9._-]+)+$")
                self.assertTrue(entry["displayName"] and entry["type"])
                self.assertEqual(("url" in entry) + ("data" in entry), 1)
                self.assertTrue(2 <= len(entry.get("representativeQueries", [])) <= 5)
                ids.append(entry["identifier"])
        self.assertEqual(len(ids), len(set(ids)))


class AgentFilesPointAtTheRelease(unittest.TestCase):
    def test_every_site_url_is_one_the_release_serves(self):
        urls = re.findall(r"https://[^\s\"')>`]+", LLMS + json.dumps(OPENAPI) + json.dumps(ARD))
        paths = [urlsplit(u).path or "/" for u in urls if urlsplit(u).hostname == site_host()]
        paths += re.findall(r'<link rel="(?:service-desc|ard|alternate)"[^>]* href="(/[^"]*)"', INDEX)
        self.assertGreater(len(paths), 0)
        for path in paths:
            with self.subTest(path=path):
                self.assertTrue(path in NON_FILE_PATHS or (STATIC / path.lstrip("/")).is_file(),
                                f"{path} is neither a route nor a file under webapp/static")

    def test_every_static_file_ships_in_the_fronts_release(self):
        files = {p.relative_to(REPO).as_posix() for p in STATIC.rglob("*") if p.is_file()}
        self.assertEqual(files - set(front_manifest()["git"]), set())


if __name__ == "__main__":
    unittest.main()
