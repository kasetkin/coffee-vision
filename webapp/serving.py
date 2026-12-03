"""The serving limits, read from webapp/serving.toml (ticket OPS-8 D17, D24; ADR 0045).

    python webapp/serving.py --for front-site                       NAME=value lines for that template
    git show <sha>:webapp/serving.toml | python webapp/serving.py --file - --for inference-unit

The front's check service imports it at start-up; the deploy runs it to render the templates. Stdlib only (tomllib),
so both the front and the deploying machine run it as it is.
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

FILE = Path(__file__).resolve().with_name("serving.toml")
# What the file holds, every key required: a whole number above 0, or a true/false switch. A key the reader does not
# know is refused rather than ignored, since a misspelt one would leave the real limit at a value nobody chose.
SCHEMA: dict[str, dict[str, type]] = {
    "front": {"max_upload_mb": int, "form_allowance_kb": int, "max_pixels": int, "raw_max_pixels": int,
              "upload_timeout_s": int, "answer_timeout_s": int, "proxy_read_timeout_s": int, "send_timeout_s": int,
              "queue_rate_per_s": int, "queue_burst": int},
    "queue": {"places": int, "queued": bool, "heartbeat_s": int, "eof_check_s": int, "retry_s_min": int,
              "retry_s_max": int, "median_window": int, "stop_drain_s": int},
    "inference": {"gate": int, "max_upload_mb": int, "proxy_read_timeout_s": int, "gunicorn_timeout_s": int},
}


class ServingConfigError(ValueError):
    """The file is not one the reader can trust: its message names the section and key."""


def loads(text: str) -> dict:
    try:
        config = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ServingConfigError(f"serving.toml is not TOML: {e}") from None
    problems = [f"[{s}] is not a section serving.toml has" for s in config if s not in SCHEMA]
    for section, keys in SCHEMA.items():
        got = config.get(section)
        if not isinstance(got, dict):
            problems.append(f"[{section}] is missing")
            continue
        problems += [f"[{section}] {k} is not a key serving.toml has" for k in got if k not in keys]
        for key, kind in keys.items():
            if key not in got:
                problems.append(f"[{section}] {key} is missing")
            elif kind is bool and not isinstance(got[key], bool):
                problems.append(f"[{section}] {key} = {got[key]!r} is not true or false")
            elif kind is int and (type(got[key]) is not int or got[key] <= 0):
                problems.append(f"[{section}] {key} = {got[key]!r} is not a whole number above 0")
    if problems:
        raise ServingConfigError("; ".join(problems))
    return config


def load(path: Path = FILE) -> dict:
    return loads(path.read_text())


def front_gate(config: dict) -> int:
    """The front's nginx limit_conn: the places, or places + 2 once the check service queues and refuses a full queue
    itself, the gate then only its backstop (OPS-8 D12, R2)."""
    queue = config["queue"]
    return queue["places"] + 2 if queue["queued"] else queue["places"]


# The templates the deploy renders from the file (webapp/deploy/), by the name --for takes.
TEMPLATES = {"front-site": "coffee-cv-front.nginx.conf.template", "inference-site": "coffee-cv.nginx.conf.template",
             "inference-unit": "coffee-cv-web.service.template"}


def template_values(config: dict, template: str) -> dict[str, str]:
    """What the template substitutes, by name, as render_template.py takes it: the file's values with their units
    (nginx's 60s, 41024k, 10r/s), and those computed from more than one key."""
    front, inference = config["front"], config["inference"]
    values = {
        "front-site": {
            "FRONT_LIMIT_CONN": str(front_gate(config)),
            "FRONT_CLIENT_MAX_BODY_SIZE": f"{front['max_upload_mb'] * 1024 + front['form_allowance_kb']}k",
            "FRONT_MAX_UPLOAD_MB": str(front["max_upload_mb"]),
            "FRONT_PROXY_READ_TIMEOUT": f"{front['proxy_read_timeout_s']}s",
            "FRONT_SEND_TIMEOUT": f"{front['send_timeout_s']}s",
            "FRONT_QUEUE_RATE": f"{front['queue_rate_per_s']}r/s",
            "FRONT_QUEUE_BURST": str(front["queue_burst"]),
            "FRONT_QUEUE_RETRY_AFTER": str(config["queue"]["retry_s_max"])},
        "inference-site": {
            "INFERENCE_LIMIT_CONN": str(inference["gate"]),
            "INFERENCE_CLIENT_MAX_BODY_SIZE": f"{inference['max_upload_mb']}m",
            "INFERENCE_PROXY_READ_TIMEOUT": f"{inference['proxy_read_timeout_s']}s"},
        "inference-unit": {
            "GUNICORN_TIMEOUT": str(inference["gunicorn_timeout_s"])},
    }
    return values[template]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", default=str(FILE), help="the file to read, - for stdin (default: the one beside this)")
    ap.add_argument("--for", dest="template", required=True, choices=TEMPLATES,
                    help="the template whose NAME=value lines to print, for webapp/deploy/render_template.py")
    args = ap.parse_args(argv)
    try:
        config = loads(sys.stdin.read() if args.file == "-" else Path(args.file).read_text())
    except ServingConfigError as e:
        raise SystemExit(f"serving: {e}") from None
    sys.stdout.write("".join(f"{name}={value}\n" for name, value in template_values(config, args.template).items()))


if __name__ == "__main__":
    main()
