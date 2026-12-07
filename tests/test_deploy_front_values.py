"""scripts/deploy_webapp.sh's front_values (ticket OPS-34, plan P1, D1, D2): DOMAIN, TLS_CERT and TLS_KEY read from the
site the front's live release rendered, current/front.nginx.conf. An unset value takes the front's; a given one that
is the same passes; a given one that differs stops the run unless DOMAIN_CHANGE=1. A site that exists but whose value
cannot be read unambiguously stops the run, naming the file and the key, rather than passing as a fresh front would.
Plain unittest.

    python -m unittest tests.test_deploy_front_values -v

The deploy script is sourced and front_values called as every mode calls it, with FRONT_HOST=local against a scratch
root, as tests/test_deploy_domain_probe.py does; the refusal of an unreadable site also runs through the CLI's
--verify, where front_values runs before anything else.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "deploy_webapp.sh"

LIVE = {"DOMAIN": "live.invalid", "TLS_CERT": "/etc/ssl/live/cert.pem", "TLS_KEY": "/etc/ssl/live/key.pem"}


def site(domain: str = LIVE["DOMAIN"], cert: str = LIVE["TLS_CERT"], key: str = LIVE["TLS_KEY"], extra: str = "") -> str:
    """The front's site as its template renders it (webapp/deploy/coffee-cv-front.nginx.conf.template), trimmed."""
    return f"""# keyed on the server_name below
limit_conn_zone $server_name zone=coffee_cv_front_inflight:1m;
server {{
    listen 127.0.0.1:12347 ssl;
    server_name {domain};

    ssl_certificate     {cert};
    ssl_certificate_key {key};
}}
{extra}"""


class FrontValues(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fe_root = self.tmp / "fe" / "coffee-cv"
        self.release = self.fe_root / "releases" / "r1"
        self.release.mkdir(parents=True)
        (self.fe_root / "current").symlink_to(self.release)
        self.conf = self.fe_root / "current" / "front.nginx.conf"

    def env(self, **given: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if k not in ("DOMAIN", "TLS_CERT", "TLS_KEY", "DOMAIN_CHANGE", "PUBLIC_URL")}
        return {**env, "HOST": "local", "FRONT_HOST": "local", "FRONT_APP_ROOT": str(self.fe_root),
                "APP_USER": "test", "FRONT_USER": "test", "DEPLOY_SCRATCH": str(self.tmp / "scratch"), **given}

    def front_values(self, **given: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", 'source "$1"; front_values; echo "SET DOMAIN=$DOMAIN TLS_CERT=$TLS_CERT TLS_KEY=$TLS_KEY '
             'PUBLIC_URL=$PUBLIC_URL"', "_", str(SCRIPT)],
            env=self.env(**given), cwd=self.tmp, capture_output=True, text=True, timeout=60)

    def test_unset_values_take_the_front_s(self):
        self.conf.write_text(site())
        r = self.front_values()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name, value in LIVE.items():
            self.assertIn(f"{name}={value} (the front's live release)", r.stdout)
        self.assertIn("SET DOMAIN=live.invalid TLS_CERT=/etc/ssl/live/cert.pem TLS_KEY=/etc/ssl/live/key.pem "
                      "PUBLIC_URL=https://live.invalid", r.stdout)

    def test_given_values_the_same_as_the_front_s_pass(self):
        """The old behaviour, where the caller gives all three, still passes when they are the front's."""
        self.conf.write_text(site())
        r = self.front_values(**LIVE)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name, value in LIVE.items():
            self.assertIn(f"{name}={value} (given, the same as the front's live release)", r.stdout)

    def test_a_given_value_that_differs_stops_the_run(self):
        self.conf.write_text(site())
        r = self.front_values(DOMAIN="elsewhere.invalid")
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DOMAIN=elsewhere.invalid differs from the front's live live.invalid", r.stderr)
        self.assertIn("DOMAIN_CHANGE=1", r.stderr)

    def test_a_front_with_no_live_release_leaves_the_given_values(self):
        (self.fe_root / "current").unlink()
        r = self.front_values(DOMAIN="fresh.invalid")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DOMAIN=fresh.invalid (given: the front has no live release that names it)", r.stdout)
        self.assertIn("TLS_CERT is not set, and the front has no live release that names it", r.stdout)

    def test_a_value_that_cannot_be_read_unambiguously_stops_the_run(self):
        """A live site whose value does not parse must not pass as a fresh front would, letting any value through."""
        cases = {
            "two server_name tokens": ("DOMAIN", "server_name", site(domain="live.invalid www.live.invalid")),
            "a quoted certificate path": ("TLS_CERT", "ssl_certificate", site(cert='"/etc/ssl/live/cert.pem"')),
            "a second server block that disagrees": (
                "DOMAIN", "server_name",
                site(extra="server {\n    listen 127.0.0.1:12348 ssl;\n    server_name other.invalid;\n}\n")),
            "no ssl_certificate_key": ("TLS_KEY", "ssl_certificate_key",
                                       site().replace("    ssl_certificate_key /etc/ssl/live/key.pem;\n", "")),
        }
        for what, (name, key, text) in cases.items():
            with self.subTest(what):
                self.conf.write_text(text)
                for given in ({}, {name: "anything.invalid"}):
                    r = self.front_values(**given)
                    self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertIn("DEPLOY FAILED", r.stderr)
                    self.assertIn(str(self.conf), r.stderr)
                    self.assertIn(f"its {key} cannot be read unambiguously", r.stderr)
                    self.assertNotIn("SET DOMAIN", r.stdout)

    def test_the_cli_stops_on_an_unreadable_site_before_anything_else(self):
        self.conf.write_text(site(domain="live.invalid www.live.invalid"))
        r = subprocess.run([str(SCRIPT), "--verify"], env=self.env(DOMAIN="anything.invalid"), cwd=self.tmp,
                           capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("its server_name cannot be read unambiguously", r.stderr)
        self.assertNotIn("Verify what current serves", r.stdout)


if __name__ == "__main__":
    unittest.main()
