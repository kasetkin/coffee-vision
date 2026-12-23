"""coffeecv.warmer_chart: reading the warmer's log piece by piece, and what the page is given to draw."""

import json
import re
import unittest
from datetime import UTC, datetime

from coffeecv import warmer_chart as wc


def line(t: float, state: str = "warm", hdd: dict | None = None, limits: dict | None = None, **temps: float) -> bytes:
    return json.dumps({"time": datetime.fromtimestamp(t, UTC).isoformat(), "state": state, "temps": temps}
                      | ({} if hdd is None else {"hdd": hdd})
                      | ({} if limits is None else {"limits": limits})).encode() + b"\n"


class FakeHost:
    def __init__(self, **files: bytes):
        self.files, self.sent = files, 0

    def __call__(self, command: str) -> bytes:
        if "stat" in command:
            return "".join(f"{len(b)} {n}\n" for n, b in self.files.items()).encode()
        start, name = re.fullmatch(r"tail -c \+(\d+) ~/warmer/(\S+)", command).groups()
        out = self.files[name][int(start) - 1:]
        self.sent += len(out)
        return out


class TestLog(unittest.TestCase):
    def test_an_update_reads_only_what_is_new_and_a_half_line_later(self):
        a, b, c = line(100, GPU=30), line(160, GPU=31), line(220, GPU=32)
        host = FakeHost(dec=a + b[:20])
        log = wc.Log(host)
        self.assertEqual([r[0] for r in log.update()], [100])
        host.files["dec"] = a + b
        host.files["jan"] = c
        host.sent = 0
        self.assertEqual([r[0] for r in log.update()], [100, 160, 220])
        self.assertEqual(host.sent, len(b) + len(c))

    def test_a_shortened_file_is_read_again(self):
        host = FakeHost(dec=line(100, GPU=30) + line(160, GPU=31))
        log = wc.Log(host)
        log.update()
        host.files["dec"] = line(500, GPU=40)
        self.assertEqual([r[0] for r in log.update()], [500])

    def test_a_broken_line_is_skipped(self):
        self.assertEqual(len(wc.parse(line(1, GPU=1) + b'{"time": "2026-\n' + line(2, GPU=2))), 2)


class TestChart(unittest.TestCase):
    def test_range_states_and_a_sensor_that_comes_and_goes(self):
        readings = wc.parse(line(0, GPU=10) + line(9940, GPU=30) + line(10000, "run", GPU=32, X=5) + line(10400, GPU=31))
        d = wc.chart(readings, hours=0.2, now=10400)
        self.assertEqual(d["times"], [9940, 10000, 10400])
        self.assertEqual({s["key"]: s["values"] for s in d["sensors"]}, {"GPU": [30, 32, 31], "X": [None, 5, None]})
        self.assertEqual((d["seconds"]["run"], d["seconds"]["warm"]), (60, 0))  # 400 s of silence count for nothing
        self.assertEqual(len(wc.chart(readings, 0, 10400)["times"]), 4)

    def test_no_readings(self):
        self.assertEqual(wc.chart([], 24, 0)["times"], [])

    def test_a_long_range_is_averaged_but_keeps_its_extremes_and_its_heating(self):
        readings = [wc.Reading(60.0 * i, "run" if i == 5000 else "warm", {"GPU": 90.0 if i == 5000 else 30.0}) for i in range(10000)]
        d = wc.chart(readings, 0, 0, max_points=100)
        self.assertLessEqual(len(d["times"]), 101)
        self.assertEqual(d["sensors"][0]["max"], 90)
        self.assertEqual(d["states"].count("run"), 1)
        self.assertGreater(d["gap"], d["times"][1] - d["times"][0])

    def test_heating_runs_start_at_the_reading_before_and_keep_their_modes(self):
        cold = {"asusec VRM": 20.0, "GPU": 30.0, "asus_wmi_sensors Motherboard Temperature": 22.0}
        states = [(0, "warm"), (60, "warm"), (70, "run"), (80, "run"), (90, "run+gpu"), (100, "run"), (160, "warm"),
                  (170, "gpu"), (230, "paused"), (900, "run"), (910, "run")]
        d = wc.chart([wc.Reading(float(t), s, cold) for t, s in states], 0, 910)
        first, second, third = d["runs"]
        self.assertEqual(first["parts"], [["run", 60, 80], ["run+gpu", 80, 90], ["run", 90, 100]])
        self.assertEqual((first["start"], first["end"], first["cold"]), (60, 100, ["Motherboard", 22.0]))
        self.assertEqual(second["parts"], [["gpu", 160, 170]])
        self.assertEqual((third["start"], third["ongoing"], first["ongoing"]), (900, True, False))  # silence before 900
        self.assertEqual(sum(p[2] - p[1] for r in d["runs"] for p in r["parts"]),
                         sum(d["seconds"][s] for s in wc.HEATING))

    def test_a_disk_heats_apart_from_the_cpu_and_does_not_count_as_its_cold_sensor(self):
        a, b = "drivetemp@4:0:0:0", "drivetemp@2:0:0:0"
        temps = {f"{a} temp1": 20.0, "asus_wmi_sensors Motherboard Temperature": 22.0}
        old = wc.parse(line(0, **temps) + line(60, "run", **temps))
        self.assertEqual(wc.chart(old, 0, 60)["disks"], [])
        self.assertEqual(wc.chart(old, 0, 60)["runs"][0]["cold"], ["Hard disk, SATA 4", 20.0])  # it did count then
        new = wc.parse(b"".join(line(t, s, {a: h, b: "warm"}, **temps) for t, s, h in [
            (0, "warm", "warm"), (60, "warm", "run"), (120, "run", "run"), (180, "run", "paused"), (240, "warm", "run")]))
        d = wc.chart(new, 0, 240)
        self.assertEqual([(r["start"], r["end"], r["cold"]) for r in d["runs"]], [(60, 180, ["Motherboard", 22.0])])
        self.assertEqual([k["name"] for k in d["disks"]], ["Hard disk, SATA 2", "Hard disk, SATA 4"])
        self.assertEqual([(r["start"], r["end"], r["ongoing"]) for r in d["disks"][1]["runs"]], [(0, 120, False), (180, 240, True)])
        self.assertEqual(d["disks"][0]["runs"], [])

    def test_thresholds_are_the_logged_ones_and_never_averaged(self):
        old, new = {"start": 23, "target": 25, "hdd_start": 21, "hdd_target": 23}, {"start": 23, "target": 25, "hdd_start": 10, "hdd_target": 12}
        readings = wc.parse(line(0, GPU=30) + b"".join(line(60 * i, limits=old if i < 505 else new, GPU=30) for i in range(1, 1000)))
        d = wc.chart(readings, 0, 0)
        self.assertEqual((d["limits"]["hdd_target"][0], d["limits"]["hdd_target"][1], d["limits"]["hdd_target"][-1]), (None, 23, 12))
        thin = wc.chart(readings, 0, 0, max_points=100)["limits"]
        self.assertEqual(set(thin["hdd_target"]), {23, 12})
        self.assertEqual(set(thin["target"]), {25})

    def test_names(self):
        self.assertEqual(wc.display("nvme@SAMSUNG_MZALQ512HBLU-00BL2 Composite"), ("NVMe SAMSUNG MZALQ512HBLU-00BL2", True))
        self.assertEqual(wc.display("drivetemp@4:0:0:0 temp1"), ("Hard disk, SATA 4", True))
        self.assertEqual(wc.display("jc42@0-001a temp1"), ("Memory a", True))
        self.assertEqual(wc.display("asusec VRM"), ("VRM, second board chip (unreliable)", False))
        self.assertEqual(wc.display("new sensor"), ("new sensor", True))


if __name__ == "__main__":
    unittest.main()
