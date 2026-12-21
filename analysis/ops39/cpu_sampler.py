"""OPS-39 P5: sample CPU state beside a timing run, without root, every `--every` seconds until `--until` exists.

    python analysis/ops39/cpu_sampler.py --out ~/ops39_cpu.csv --until ~/ops39_uefi2_status.log

One CSV row per sample: time, the effective MHz of each logical CPU (/proc/cpuinfo, from the APERF/MPERF counters,
so the clock actually run, not the P-state asked for), each one's busy share since the last sample (/proc/stat),
and every hwmon reading the kernel exposes (on bighome: k10temp Tctl and Tdie; the ASUS EC's CPU core voltage, CPU
current, chipset, CPU and VRM temperatures and its one fan header; since BIOS 6254, asus_wmi_sensors' named fans,
rails and temperatures; the DIMMs' jc42 temperatures; the NVMe's temperatures), and RAM and swap in use. It prints
the machine's fixed state once at the start: firmware, governor, P-states, boost, SMT and the RAM's speed. The board's other fan
headers (CPU_FAN, CHA_FAN1-3) are on the Super I/O chip, an ITE IT8665E, which needs the out-of-tree it87 driver
(github.com/frankcrawford/it87, loaded by the owner 2026-12-21); its fans are named by FAN_HEADERS. It also prints the cpufreq P-state residency (time_in_state) at start and end.
What needs root (MSRs for turbostat, the bus clock, DIMM timings) is not read; the multiplier is MHz / 100.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

HWMON = Path("/sys/class/hwmon")
# bighome (ASUS PRIME X470-PRO, ITE IT8665E via the out-of-tree it87 driver): fan inputs to header names, by the
# board's numbering and the owner's fans on CPU_FAN, CHA_FAN1 and CHA_FAN3 (fan3, CHA_FAN2, reads 0).
FAN_HEADERS = {("it8665", "fan1"): "CPU_FAN", ("it8665", "fan2"): "CHA_FAN1", ("it8665", "fan4"): "CHA_FAN3"}


def mhz() -> list[float]:
    return [float(line.split(":")[1]) for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("cpu MHz")]


def cpu_times() -> list[tuple[int, int]]:
    out = []
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + v[4]
            out.append((sum(v) - idle, sum(v)))
    return out


def sensors() -> dict[str, float]:
    got = {}
    for d in sorted(HWMON.iterdir()):
        name = (d / "name").read_text().strip()
        if name == "jc42":                                       # one per DIMM: tell them apart by I2C address
            name += "@" + (d / "device").resolve().name
        for f in sorted(d.glob("*_input")):
            label_f = d / f.name.replace("_input", "_label")
            stem = f.name.removesuffix("_input")
            label = label_f.read_text().strip() if label_f.exists() else FAN_HEADERS.get((name, stem), stem)
            try:
                raw = int(f.read_text())
            except OSError:
                continue
            unit = {"temp": "C", "in": "V", "curr": "A", "fan": "RPM", "power": "W"}.get(f.name.split("_")[0].rstrip("0123456789"))
            if unit:
                got[f"{name}:{label} {unit}"] = raw if unit == "RPM" else raw / (1e6 if unit == "W" else 1000)
    return got


def memory() -> dict[str, float]:
    kb = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        kb[k] = int(v.split()[0])
    return {"mem used MiB": round((kb["MemTotal"] - kb["MemAvailable"]) / 1024),
            "swap used MiB": round((kb["SwapTotal"] - kb["SwapFree"]) / 1024)}


def setup() -> str:
    """The machine's fixed state, once: firmware, governor, P-states, boost, SMT, RAM speed (sysfs and inxi)."""
    def rd(path: str) -> str:
        try:
            return Path(path).read_text().strip()
        except OSError:
            return "?"
    cpufreq = "/sys/devices/system/cpu/cpu0/cpufreq/"
    parts = [f"bios={rd('/sys/class/dmi/id/bios_version')} ({rd('/sys/class/dmi/id/bios_date')})",
             f"board={rd('/sys/class/dmi/id/board_name')}",
             f"governor={rd(cpufreq + 'scaling_governor')}", f"driver={rd(cpufreq + 'scaling_driver')}",
             f"pstates_khz={rd(cpufreq + 'scaling_available_frequencies')}", f"boost={rd(cpufreq + 'boost')}",
             f"smt={rd('/sys/devices/system/cpu/smt/active')}"]
    try:
        import subprocess
        out = subprocess.run(["inxi", "-m", "-c0"], capture_output=True, text=True, timeout=30).stdout
        parts += [" ".join(ln.split()) for ln in out.splitlines() if "speed" in ln]
    except (OSError, subprocess.SubprocessError):
        parts.append("inxi unavailable")
    return "; ".join(parts)


def residency() -> str:
    f = Path("/sys/devices/system/cpu/cpu0/cpufreq/stats/time_in_state")
    return " ".join(f"{int(a) // 1000}MHz={b}" for a, b in (ln.split() for ln in f.read_text().splitlines()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--until", type=Path, required=True, help="stop once this file exists")
    p.add_argument("--every", type=float, default=5.0)
    args = p.parse_args()

    print(f"setup: {setup()}", flush=True)
    print(f"start {time.strftime('%T')} time_in_state (10 ms units): {residency()}", flush=True)
    prev = cpu_times()
    with args.out.open("w", newline="") as fh:
        w = None
        while not args.until.exists():
            time.sleep(args.every)
            now = cpu_times()
            busy = [(b - pb) / max(t - pt, 1) for (b, t), (pb, pt) in zip(now, prev)]
            prev = now
            row = {"time": time.strftime("%T")}
            row |= {f"mhz{i}": round(m) for i, m in enumerate(mhz())}
            row |= {f"busy{i}": round(x, 3) for i, x in enumerate(busy)}
            row |= memory()
            row |= sensors()
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            fh.flush()
    print(f"end {time.strftime('%T')} time_in_state (10 ms units): {residency()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
