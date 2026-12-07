"""scripts/deploy_webapp.sh's domain probe (ticket OPS-34, plan P2): front_preflight sends one request to the public
page before anything is built or stopped. A TLS handshake that does not complete stops the run; a page that is not
the front's current release's, after a good handshake, is a note (D3, R2, R3). PUBLIC_URL= skips it. Plain unittest.

    python -m unittest tests.test_deploy_domain_probe -v

The deploy script is sourced, not run, and probe_domain called as front_preflight calls it, with FRONT_HOST=local
against a scratch root, as tests/test_deploy_model_picture.py does. The domain is a local HTTPS server on 127.0.0.1
with a self-signed certificate that curl trusts through CURL_CA_BUNDLE; a certificate curl does not trust stands for a
domain the proxy hands to another target (OPS-33, 2026-12-06), and a plain-HTTP server for one that speaks no TLS.
"""
from __future__ import annotations

import hashlib
import http.server
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "deploy_webapp.sh"

INDEX = b"<!doctype html><title>the front's current release</title>\n"


def certificate(directory: Path, name: str) -> tuple[Path, Path]:
    """A self-signed certificate for 127.0.0.1, and its key."""
    cert, key = directory / f"{name}.cert.pem", directory / f"{name}.key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                    "-days", "1", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return cert, key


class Site:
    """A local web server that answers every GET with `page` and records the requests' headers; over TLS when given a
    certificate."""

    def __init__(self, page: bytes, cert: Path | None = None, key: Path | None = None, status: int = 200):
        self.page, self.status, self.headers = page, status, []
        site = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                site.headers.append(dict(self.headers))
                self.send_response(site.status)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(site.page)))
                self.end_headers()
                self.wfile.write(site.page)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        if cert is not None:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                                       daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"https://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class ProbeDomain(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.cert, self.key = certificate(self.tmp, "ours")
        self.fe_root = self.tmp / "fe" / "coffee-cv"
        release = self.fe_root / "releases" / "r1"
        (release / "webapp" / "static").mkdir(parents=True)
        (release / "webapp" / "static" / "index.html").write_bytes(INDEX)
        (self.fe_root / "current").symlink_to(release)

    def site(self, page: bytes = INDEX, tls: bool = True, cert: Path | None = None, key: Path | None = None,
             status: int = 200) -> Site:
        s = Site(page, (cert or self.cert) if tls else None, (key or self.key) if tls else None, status)
        self.addCleanup(s.close)
        return s

    def probe(self, public_url: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "HOST": "local", "FRONT_HOST": "local", "FRONT_APP_ROOT": str(self.fe_root),
               "APP_USER": "test", "FRONT_USER": "test", "DOMAIN": "probe.invalid", "PUBLIC_URL": public_url,
               "CURL_CA_BUNDLE": str(self.cert), "DEPLOY_SCRATCH": str(self.tmp / "scratch")}
        return subprocess.run(["bash", "-c", 'source "$1"; probe_domain', "_", str(SCRIPT)], env=env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=60)

    def test_a_failed_handshake_stops_the_run(self):
        """A server that speaks no TLS, and one whose certificate curl does not trust (another target's)."""
        theirs = certificate(self.tmp, "theirs")
        for what, site in (("no TLS", self.site(tls=False)), ("another certificate", self.site(cert=theirs[0],
                                                                                                 key=theirs[1]))):
            with self.subTest(what):
                r = self.probe(site.url)
                self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("DEPLOY FAILED", r.stderr)
                self.assertIn("TLS handshake", r.stderr)
                self.assertIn(site.url, r.stderr)
                self.assertIn("nothing built, staged or stopped", r.stderr)

    def test_nothing_listening_stops_the_run(self):
        s = self.site()
        url = s.url
        s.close()
        r = self.probe(url)
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("TLS handshake", r.stderr)

    def test_the_front_s_current_page_passes(self):
        s = self.site()
        r = self.probe(s.url)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"ok    domain probe: {s.url}/ answers 200, the front's current release's page "
                      f"(sha256 {hashlib.sha256(INDEX).hexdigest()[:16]})", r.stdout)
        self.assertEqual([h.get("X-Coffee-CV-Probe") for h in s.headers], ["verify"])

    def test_another_page_after_a_good_handshake_is_a_note(self):
        s = self.site(b"<!doctype html><title>not ours</title>\n")
        r = self.probe(s.url)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("NOTE  domain probe:", r.stdout)
        self.assertIn("is not the front's current release's", r.stdout)
        self.assertNotIn("DEPLOY FAILED", r.stderr)

    def test_a_broken_site_after_a_good_handshake_is_a_note(self):
        """R3: the deploy meant to mend a site that answers 502 must run."""
        s = self.site(b"bad gateway\n", status=502)
        r = self.probe(s.url)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"NOTE  domain probe: {s.url}/ completed its TLS handshake, then answered 502", r.stdout)

    def test_a_front_with_no_current_release_is_a_note(self):
        (self.fe_root / "current").unlink()
        s = self.site()
        r = self.probe(s.url)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("NOTE  domain probe:", r.stdout)
        self.assertIn("no current release", r.stdout)

    def test_an_empty_public_url_skips_the_probe(self):
        r = self.probe("")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("domain probe SKIPPED (PUBLIC_URL is empty)", r.stdout)


if __name__ == "__main__":
    unittest.main()
