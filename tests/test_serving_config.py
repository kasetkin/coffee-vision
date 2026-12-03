"""webapp/serving.toml, the one file of serving limits (ticket OPS-8 P1, D17, D24; ADR 0045). Plain unittest.

    python -m unittest tests.test_serving_config

webapp/serving.py reads the file (stdlib only: the front and the deploying machine both run it), refuses one that is
not what it expects, and gives each deploy template the values it substitutes, NAME=value as render_template.py takes
them. The check service takes its limits from it too. A template that keeps a literal for a value the file holds, or
the code a constant of its own, is the drift this file exists to stop: these tests fail on either.
"""
from __future__ import annotations

import re
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEPLOY = REPO / "webapp" / "deploy"
sys.path.insert(0, str(DEPLOY))
sys.path.insert(0, str(REPO / "webapp" / "front"))
from render_template import render  # noqa: E402

from webapp import serving  # noqa: E402

FILE_TEXT = (REPO / "webapp" / "serving.toml").read_text()


# Each template the deploy renders from the file, and the deploy's own values for it (scripts/deploy_webapp.sh's).
DEPLOY_VALUES = {
    "front-site": {"DOMAIN": "coffee.test", "FRONT_PORT": "12347", "CHECK_PORT": "8100", "APP_ROOT": "/opt/coffee-cv",
                   "TLS_CERT": "/etc/ssl/cert.pem", "TLS_KEY": "/etc/ssl/key.pem"},
    "inference-site": {"INFERENCE_ADDR": "100.64.0.1", "INFERENCE_PORT": "12346", "PORT": "8000"},
    "inference-unit": {"SERVICE_USER": "coffee-cv", "RELEASE_DIR": "/opt/coffee-cv/current", "PORT": "8000",
                       "LOG_DIR": "/var/log/coffee-cv"},
}


def rendered(template: str, deploy_values: dict[str, str], config: dict | None = None) -> str:
    """A template as the deploy renders it: its deploy values and the file's (OPS-8 P1)."""
    values = deploy_values | serving.template_values(config or serving.load(), template)
    return render((DEPLOY / serving.TEMPLATES[template]).read_text(), values)


class TheTemplatesRenderFromTheFile(unittest.TestCase):
    """Every template renders from the file, with each of its values where today's literal was."""

    def test_each_value_is_where_the_template_held_it(self):
        for template, lines in {
            "front-site": ["limit_conn coffee_cv_front_inflight 12;", "client_max_body_size 41024k;",
                           "proxy_read_timeout 60s;", "send_timeout 60s;",
                           """return 413 '{"error": "this photo is over the 40 MB limit"}';""",
                           "limit_req_zone $server_name zone=coffee_cv_front_queue:1m rate=10r/s;",
                           "limit_req zone=coffee_cv_front_queue burst=50 nodelay;",
                           'add_header Retry-After "30" always;'],
            "inference-site": ["limit_conn coffee_cv_inflight 1;", "client_max_body_size 20m;",
                               "proxy_read_timeout 30s;"],
            "inference-unit": ["--worker-class sync -b 127.0.0.1:8000 --timeout 30 --no-control-socket"],
        }.items():
            text = rendered(template, DEPLOY_VALUES[template])
            for line in lines:
                with self.subTest(template=template, line=line):
                    self.assertIn(line, text)

    def test_every_key_a_template_holds_moves_its_render(self):
        """A literal left in a template for a key the file holds: changing the key would not change the render."""
        holds = {
            "front-site": {("front", "max_upload_mb"), ("front", "form_allowance_kb"),
                           ("front", "proxy_read_timeout_s"), ("front", "send_timeout_s"), ("queue", "places"),
                           ("front", "queue_rate_per_s"), ("front", "queue_burst"), ("queue", "retry_s_max")},
            "inference-site": {("inference", "gate"), ("inference", "max_upload_mb"),
                               ("inference", "proxy_read_timeout_s")},
            "inference-unit": {("inference", "gunicorn_timeout_s")},
        }
        self.assertEqual(set(DEPLOY_VALUES), set(serving.TEMPLATES))
        for template, deploy_values in DEPLOY_VALUES.items():
            today = rendered(template, deploy_values)
            for section, keys in serving.SCHEMA.items():
                for key, kind in keys.items():
                    if kind is not int:
                        continue
                    config = serving.load()
                    config[section][key] += 7
                    with self.subTest(template=template, key=f"[{section}] {key}"):
                        moved = rendered(template, deploy_values, config) != today
                        self.assertEqual(moved, (section, key) in holds[template])


class TheFileHoldsTodaysLimits(unittest.TestCase):
    """P1 moved numbers without changing them: what each template gets is what it held as a literal at 2c95a16, but
    for the front's gate, 12 since the check service queues (OPS-8 P2: 10 places, D1, D12), and the front's read
    timeout, 60 s since progress lines keep a waiting answer talking (OPS-8 P3, D15, D21)."""

    def test_the_fronts_site_gets_its_gate_body_cap_and_timeouts(self):
        self.assertEqual(serving.template_values(serving.load(), "front-site"), {
            "FRONT_LIMIT_CONN": "12", "FRONT_CLIENT_MAX_BODY_SIZE": "41024k", "FRONT_MAX_UPLOAD_MB": "40",
            "FRONT_PROXY_READ_TIMEOUT": "60s", "FRONT_SEND_TIMEOUT": "60s",
            "FRONT_QUEUE_RATE": "10r/s", "FRONT_QUEUE_BURST": "50", "FRONT_QUEUE_RETRY_AFTER": "30"})

    def test_the_inference_hosts_site_gets_its_gate_and_read_timeout(self):
        self.assertEqual(serving.template_values(serving.load(), "inference-site"),
                         {"INFERENCE_LIMIT_CONN": "1", "INFERENCE_CLIENT_MAX_BODY_SIZE": "20m",
                          "INFERENCE_PROXY_READ_TIMEOUT": "30s"})

    def test_the_inference_hosts_app_caps_uploads_as_its_nginx_does(self):
        """webapp/app.py runs on the inference host, whose tree has no serving.toml read at start-up, so its cap is a
        literal held here to the file's [inference] max_upload_mb, which its nginx's client_max_body_size renders."""
        app = (REPO / "webapp" / "app.py").read_text()
        found = re.search(r"^MAX_UPLOAD_BYTES = (\d+) \* 1024 \* 1024\b", app, re.M)
        self.assertIsNotNone(found, "webapp/app.py has no MAX_UPLOAD_BYTES = <MB> * 1024 * 1024")
        self.assertEqual(int(found[1]), serving.load()["inference"]["max_upload_mb"])

    def test_the_inference_hosts_unit_gets_gunicorns_timeout(self):
        self.assertEqual(serving.template_values(serving.load(), "inference-unit"), {"GUNICORN_TIMEOUT": "30"})


class TheFrontsGateIsComputed(unittest.TestCase):
    """limit_conn is never typed (D17): the places while the check service does not queue, places + 2 once it does."""

    def test_the_gate_is_the_places_until_the_check_service_queues(self):
        config = serving.loads(FILE_TEXT.replace("queued = true", "queued = false"))
        self.assertEqual(serving.template_values(config, "front-site")["FRONT_LIMIT_CONN"], "10")

    def test_a_queue_of_10_places_is_a_gate_of_12(self):
        self.assertIn("\nplaces = 10\n", FILE_TEXT)
        self.assertEqual(serving.template_values(serving.loads(FILE_TEXT), "front-site")["FRONT_LIMIT_CONN"], "12")
        config = serving.loads(FILE_TEXT.replace("places = 10", "places = 4"))
        self.assertEqual(serving.template_values(config, "front-site")["FRONT_LIMIT_CONN"], "6")


class TheCheckServiceTakesItsLimitsFromTheFile(unittest.TestCase):
    """webapp/front/check_service.py reads the file at start-up (D17): its caps, ceilings and timeouts are the file's,
    and its start-up line in the journal says what it read."""

    def test_its_limits_are_todays(self):
        import check_service
        self.assertEqual((check_service.MAX_UPLOAD_BYTES, check_service.FORM_ALLOWANCE, check_service.MAX_PIXELS,
                          check_service.RAW_MAX_PIXELS, check_service.UPLOAD_TIMEOUT_S, check_service.ANSWER_TIMEOUT_S),
                         (40 * 2**20, 64 * 1024, 60_000_000, 16_000_000, 120, 60))

    def test_its_queue_is_the_files(self):   # OPS-8 P2: D1, D10, D12, D14, D16
        import check_service
        logs = tempfile.TemporaryDirectory()
        self.addCleanup(logs.cleanup)

        def handler(config=None):
            server = check_service.make_server(("127.0.0.1", 0), "http://127.0.0.1:9", Path(logs.name), config)
            self.addCleanup(server.server_close)
            return server.RequestHandlerClass

        got = handler()
        self.assertEqual((got.queue.places, got.queue.retry_bounds, got.queue.link_bits_s.maxlen, got.heartbeat_s,
                          got.eof_check_s, got.stop_drain_s), (10, (3, 30), 20, 5, 1, 30))
        got = handler(serving.loads(FILE_TEXT.replace("places = 10", "places = 4")
                                    .replace("heartbeat_s = 5", "heartbeat_s = 7")
                                    .replace("stop_drain_s = 30", "stop_drain_s = 12")))
        self.assertEqual((got.queue.places, got.heartbeat_s, got.stop_drain_s), (4, 7, 12))

    def test_a_limit_changed_in_the_file_is_the_check_services(self):
        """The service as it starts with another file: its module constants are that file's (in a process of its own,
        since they are read at import)."""
        text = (FILE_TEXT.replace("max_upload_mb = 40", "max_upload_mb = 30")
                .replace("form_allowance_kb = 64", "form_allowance_kb = 32")
                .replace("max_pixels = 60_000_000", "max_pixels = 50_000_000")
                .replace("raw_max_pixels = 16_000_000", "raw_max_pixels = 12_000_000")
                .replace("upload_timeout_s = 120", "upload_timeout_s = 90")
                .replace("answer_timeout_s = 60", "answer_timeout_s = 45"))
        code = ("import sys\n"
                f"sys.path[:0] = [{str(REPO)!r}, {str(REPO / 'webapp' / 'front')!r}]\n"
                "from webapp import serving\n"
                "text = sys.stdin.read()\n"
                "serving.load = lambda path=serving.FILE: serving.loads(text)\n"
                "import check_service as c\n"
                "print(c.MAX_UPLOAD_BYTES, c.FORM_ALLOWANCE, c.MAX_PIXELS, c.RAW_MAX_PIXELS, c.UPLOAD_TIMEOUT_S,"
                " c.ANSWER_TIMEOUT_S, c.TOO_LARGE)\n")
        run = subprocess.run([sys.executable, "-c", code], input=text, capture_output=True, text=True, cwd=REPO)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.split(" ", 6),
                         [str(30 * 2**20), str(32 * 1024), "50000000", "12000000", "90", "45",
                          "this photo is over the 30 MB limit\n"])

    def test_its_start_up_line_says_what_it_read(self):
        with tempfile.TemporaryDirectory() as logs, socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
            proc = subprocess.Popen([sys.executable, str(REPO / "webapp" / "front" / "check_service.py"),
                                     "--listen", f"127.0.0.1:{port}", "--inference", "http://127.0.0.1:9",
                                     "--log-dir", logs], stderr=subprocess.PIPE, text=True)
            try:
                line = proc.stderr.readline()
            finally:
                proc.terminate()
                proc.wait(10)
                proc.stderr.close()
        self.assertIn("webapp/serving.toml", line)
        for said in ("max_upload_mb=40", "form_allowance_kb=64", "max_pixels=60000000", "raw_max_pixels=16000000",
                     "upload_timeout_s=120", "answer_timeout_s=60"):
            self.assertIn(said, line)


class TheDeployReadsTheFileItDeploys(unittest.TestCase):
    """scripts/deploy_webapp.sh pipes the release's file (git show <sha>:webapp/serving.toml) into the reader and
    passes its NAME=value lines to render_template.py."""

    def run_reader(self, text: str, template: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", str(REPO / "webapp" / "serving.py"), "--file", "-", "--for", template],
                              input=text, capture_output=True, text=True)

    def test_it_prints_the_templates_values_as_render_template_takes_them(self):
        run = self.run_reader(FILE_TEXT.replace("gunicorn_timeout_s = 30", "gunicorn_timeout_s = 45"), "inference-unit")
        self.assertEqual((run.returncode, run.stdout), (0, "GUNICORN_TIMEOUT=45\n"), run.stderr)

    def test_every_render_of_a_template_gets_the_files_values(self):
        script = (REPO / "scripts" / "deploy_webapp.sh").read_text()
        for template, path in serving.TEMPLATES.items():
            calls = list(re.finditer(r"render \"\$SHA\" webapp/deploy/" + re.escape(path) + r"(.*?)(\)|>)", script,
                                     re.M | re.S))
            self.assertTrue(calls, f"scripts/deploy_webapp.sh no longer renders {path}")
            for call in calls:
                with self.subTest(template=template, at=script[:call.start()].count("\n") + 1):
                    self.assertIn('"${SERVING_ARGS[@]}"', call[1])
                    before = re.findall(r"serving_values \"\$SHA\" ([a-z-]+)", script[:call.start()])
                    self.assertEqual(before[-1:], [template], "the values read last before it are another template's")

    def test_the_fronts_unit_takes_nothing_from_the_file(self):   # D24: installed by the owner, as root
        script = (REPO / "scripts" / "deploy_webapp.sh").read_text()
        calls = re.findall(r'render "\$SHA" webapp/deploy/coffee-cv-front\.service\.template ([^)]*)\)', script)
        self.assertEqual(calls, ['FRONT_SERVICE_USER="$FRONT_SERVICE_USER" \\\n           '
                                 'RELEASE_DIR="$FRONT_APP_ROOT/current"'])
        self.assertNotIn("coffee-cv-front.service.template", serving.TEMPLATES.values())
        unit = (DEPLOY / "coffee-cv-front.service.template").read_text()
        directives = "".join(line for line in unit.splitlines(keepends=True) if not line.startswith("#"))
        self.assertEqual(set(re.findall(r"\$\{?([A-Z_]+)", directives)), {"FRONT_SERVICE_USER", "RELEASE_DIR"})

    def test_a_wrong_file_stops_the_deploy_with_the_reason(self):
        run = self.run_reader(FILE_TEXT.replace("gate = 1", "gate = 0"), "inference-site")
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, "")
        self.assertIn("[inference] gate", run.stderr)


class AFileThatIsWrongIsRefused(unittest.TestCase):
    """A limit the reader would misread is refused when the file is read, at the deploy or at the service's start, never
    met at a photo."""

    def assertRefused(self, text: str, says: str):
        with self.assertRaises(serving.ServingConfigError) as caught:
            serving.loads(text)
        self.assertIn(says, str(caught.exception))

    def test_an_unknown_key_is_refused(self):   # a typo would leave the real key's value unread
        self.assertRefused(FILE_TEXT.replace("places = 10", "places = 10\nplaces_ = 2"), "[queue] places_")

    def test_an_unknown_section_is_refused(self):
        self.assertRefused(FILE_TEXT + "\n[fronts]\nmax_upload_mb = 4\n", "[fronts]")

    def test_a_missing_key_is_refused(self):
        self.assertRefused(FILE_TEXT.replace("send_timeout_s = 60", ""), "[front] send_timeout_s")

    def test_a_number_that_is_not_a_positive_whole_number_is_refused(self):
        for bad in ("0", "-5", "1.5", '"60"', "true"):
            with self.subTest(value=bad):
                self.assertRefused(FILE_TEXT.replace("answer_timeout_s = 60", f"answer_timeout_s = {bad}"),
                                   "[front] answer_timeout_s")

    def test_a_switch_that_is_not_true_or_false_is_refused(self):
        self.assertRefused(FILE_TEXT.replace("queued = true", "queued = 0"), "[queue] queued")

    def test_a_file_that_is_not_toml_is_refused(self):
        self.assertRefused("[front\n", "not TOML")


if __name__ == "__main__":
    unittest.main()
