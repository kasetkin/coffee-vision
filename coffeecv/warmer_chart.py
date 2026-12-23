"""bighome's temperatures as a chart in the browser: the log scripts/warmer.sh keeps on the host.

    python -m coffeecv.warmer_chart [--port 8767] [--remote bighome]     # then open http://localhost:8767

The page reloads its data every minute, and each load reads only what the log gained since the last one, over SSH.
Nothing is written, here or on the host, and the page loads nothing from the internet. It listens on 127.0.0.1.

Each hard disk's own heating is drawn apart from the CPU's and GPU's; the log has it since 2026-12-23.

A range with more than MAX_POINTS readings is drawn as averages over equal spans of time; the table's minimum,
average and maximum are always of the readings themselves. The threshold lines are warmer.sh's defaults:
the log does not carry them, so pass --target, --hdd-target and --hyst if the service runs with others.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import threading
import time
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PAGE = Path(__file__).with_suffix(".html")
MAX_POINTS = 1500
GAP_S = 180  # the warmer reads at least every 60 s, so a longer silence means it was not running
STATES = ("warm", "paused", "run", "gpu", "run+gpu")  # a span of time that saw several is drawn as the last of these
HEATING = ("run", "gpu", "run+gpu")
HDD_HEATING = ("run",)
Reading = tuple[float, str, dict[str, float], dict[str, str] | None]  # time, state, temperatures, each disk's state
LOOPBACK_NAMES = {"localhost", "127.0.0.1", "[::1]"}

# Sensor names in the log, by pattern: the name on the page, and whether it is drawn before anyone chooses.
NAMES = [
    (r"k10temp Tdie", "CPU", True),
    (r"k10temp Tctl", "CPU control (reads 10° high)", False),
    (r"GPU", "GPU", True),
    (r"asus_wmi_sensors Motherboard Temperature", "Motherboard", True),
    (r"asus_wmi_sensors Chipset Temperature", "Chipset", True),
    (r"asus_wmi_sensors CPU Temperature", "CPU, read by the board", False),
    (r"asusec (.+)", r"\1, second board chip (unreliable)", False),
    (r"jc42@\S*?([0-9a-f]) temp1", r"Memory \1", True),
    (r"drivetemp@(\d+)\S* temp1", r"Hard disk, SATA \1", True),
    (r"nvme@(\S+) Composite", r"NVMe \1", True),
    (r"nvme@(\S+) (.+)", r"NVMe \1, \2", False),
]


def display(key: str) -> tuple[str, bool]:
    for pattern, name, main in NAMES:
        if m := re.fullmatch(pattern, key):
            return m.expand(name).replace("_", " "), main
    return key, True


class Log:
    """The host's log files, kept in memory and topped up by each `update`."""

    def __init__(self, run):
        self._run = run  # a shell command to its output, in bytes
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()
        self.readings: list[Reading] = []

    def update(self) -> list[Reading]:
        with self._lock:
            sizes = {}
            for line in self._run("cd ~/warmer && stat -c '%s %n' temps-*.jsonl").decode().splitlines():
                size, name = line.split(" ", 1)
                sizes[name] = int(size)
            if any(sizes.get(n, 0) < o for n, o in self._offsets.items()):  # a file was cut or removed: start over
                self._offsets, self.readings = {}, []
            for name in sorted(sizes):
                start = self._offsets.get(name, 0)
                if sizes[name] > start:
                    new = self._run(f"tail -c +{start + 1} ~/warmer/{shlex.quote(name)}")
                    new = new[: new.rfind(b"\n") + 1]  # a line still being written waits for the next update
                    self._offsets[name] = start + len(new)
                    self.readings += parse(new)
            self.readings.sort(key=lambda r: r[0])
            return list(self.readings)


def parse(raw: bytes) -> list[Reading]:
    out = []
    for line in raw.splitlines():
        try:
            r = json.loads(line)
            out.append((datetime.fromisoformat(r["time"]).timestamp(), r["state"], r["temps"], r.get("hdd")))
        except (ValueError, KeyError, TypeError):
            continue  # a line cut short by a power loss
    return out


def spells(readings: list[Reading], state_of, heating: tuple[str, ...]) -> list[dict]:
    """Each unbroken stretch of heating: its parts by mode, and `at`, the reading when it started. A reading's state is
    what the warmer had been doing until then, so a part begins at the reading before it."""
    runs: list[dict] = []
    for before, reading in zip(readings, readings[1:]):
        t, state = reading[0], state_of(reading)
        if state not in heating or t - before[0] > GAP_S:
            continue
        if not runs or runs[-1]["end"] != before[0]:
            runs.append({"start": before[0], "end": t, "parts": [], "at": before})
        run = runs[-1]
        run["end"] = t
        if run["parts"] and run["parts"][-1][0] == state:
            run["parts"][-1][2] = t
        else:
            run["parts"].append([state, before[0], t])
    for run in runs:
        run["ongoing"] = run["end"] == readings[-1][0]
    return runs


def heating_runs(readings: list[Reading]) -> list[dict]:
    """The CPU's and GPU's heating, and the coldest sensor when each run started. A run that ends within HEAT_CHECK_S
    (10 s) of its start, because other work paused it, leaves no reading and is not here."""
    runs = spells(readings, lambda r: r[1], HEATING)
    for run in runs:
        _, _, temps, hdd = run.pop("at")
        # As warmer.sh's coldest(). Before the log had disk states, the hard disks counted too.
        used = {k: v for k, v in temps.items() if not k.startswith("asusec") and k.split(" ")[0] not in (hdd or {})}
        cold = min(used, key=used.get, default=None)
        run["cold"] = cold and [display(cold)[0], used[cold]]
    return runs


def disk_runs(readings: list[Reading]) -> list[dict]:
    """Each hard disk that has a warmer, with its own heating runs."""
    disks = []
    for key in sorted({k for r in readings for k in r[3] or {}}):
        sensor = f"{key} temp1"
        runs = spells(readings, lambda r: (r[3] or {}).get(key), HDD_HEATING)
        for run in runs:
            temp = run.pop("at")[2].get(sensor)
            run["cold"] = None if temp is None else [display(sensor)[0], temp]
        disks.append({"key": key, "name": display(sensor)[0], "runs": runs})
    return disks


def chart(readings: list[Reading], hours: float, now: float, max_points: int = MAX_POINTS) -> dict:
    """What the page draws: the readings of the last `hours` (0: all of them), thinned to about `max_points`."""
    runs, disks = heating_runs(readings), disk_runs(readings)
    if hours:
        runs = [r for r in runs if r["end"] >= now - hours * 3600]
        for d in disks:
            d["runs"] = [r for r in d["runs"] if r["end"] >= now - hours * 3600]
        readings = [r for r in readings if r[0] >= now - hours * 3600]
    seconds = Counter(dict.fromkeys(STATES, 0.0))
    for (before, *_), (t, state, *_) in zip(readings, readings[1:]):
        if t - before <= GAP_S:
            seconds[state] += t - before
    keys = list(dict.fromkeys(k for r in readings for k in r[2]))

    groups, gap = [[r] for r in readings], GAP_S
    if len(readings) > max_points:
        first = readings[0][0]
        width = (readings[-1][0] - first) / max_points
        gap = max(GAP_S, 2.5 * width)
        by_span: dict[int, list] = {}
        for r in readings:
            by_span.setdefault(int((r[0] - first) / width), []).append(r)
        groups = list(by_span.values())

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    sensors = []
    for key in keys:
        name, main = display(key)
        values = [r[2][key] for r in readings if key in r[2]]
        sensors.append({"key": key, "name": name, "main": main, "now": readings[-1][2].get(key),
                        "min": min(values), "mean": mean(values), "max": max(values),
                        "values": [mean([r[2][key] for r in g if key in r[2]]) for g in groups]})
    return {"times": [round(sum(r[0] for r in g) / len(g), 1) for g in groups],
            "states": [max((r[1] for r in g), key=lambda s: STATES.index(s) if s in STATES else -1) for g in groups],
            "seconds": seconds, "gap": gap, "sensors": sensors, "runs": runs, "disks": disks}


def over_ssh(host: str):
    def run(command: str) -> bytes:
        done = subprocess.run(["ssh", "-C", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
                              capture_output=True, timeout=120)
        if done.returncode:
            raise OSError(done.stderr.decode(errors="replace").strip() or f"ssh {host} exited {done.returncode}")
        return done.stdout
    return run


def make_server(log: Log, host: str, port: int, target: float, hdd_target: float, hyst: float) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Another site's page must not read this one through a name it points at 127.0.0.1.
            if host == "127.0.0.1" and self.headers.get("Host", "").rsplit(":", 1)[0] not in LOOPBACK_NAMES:
                return self.answer(403, "text/plain", b"open it as localhost")
            url = urlsplit(self.path)
            if url.path == "/":
                return self.answer(200, "text/html; charset=utf-8", PAGE.read_bytes())
            if url.path != "/data":
                return self.answer(404, "text/plain", b"not found")
            try:
                hours = float(parse_qs(url.query).get("hours", ["24"])[0])
                body = chart(log.update(), hours, time.time()) | {
                    "target_c": target, "start_c": target - hyst, "hdd_target_c": hdd_target, "hdd_start_c": hdd_target - hyst}
                code = 200
            except (OSError, ValueError, subprocess.TimeoutExpired) as e:
                code, body = 502, {"error": str(e)}
            self.answer(code, "application/json", json.dumps(body).encode())

        def answer(self, code: int, kind: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remote", default="bighome", help="the SSH host that runs the warmer")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 if VS Code does not forward localhost")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--target", type=float, default=25, help="the service's TARGET_C")
    ap.add_argument("--hdd-target", type=float, default=12, help="the service's HDD_TARGET_C")
    ap.add_argument("--hyst", type=float, default=2, help="the service's HYST_C")
    args = ap.parse_args()
    server = make_server(Log(over_ssh(args.remote)), args.host, args.port, args.target, args.hdd_target, args.hyst)
    print(f"temperatures of {args.remote}: http://localhost:{args.port}   (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
