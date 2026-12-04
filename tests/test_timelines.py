"""The reading script (ticket OPS-3 P6, D13, D17's layers 4 and 5, D20). Plain unittest.

    python -m unittest tests.test_timelines

coffeecv/timelines.py reads the front's access log, the check service's log, yappy's access log and the app's log,
joins them by request ID and counts. Here on lines written in the hosts' own formats, forged, duplicate and malicious
ones included, and on tests/fixtures/ops3_rig/, the front's two logs as P4's browser check left them (an example, an
own photo and its re-run, a photo over the cap, a busy retry, a photo abandoned by leaving the page, and another
page's photo with no timeline). Those are version 1's lines, from before ML-37: the host made the preview. Since ML-37
(D15, D24, D25, D27) the front makes it and the host sends the segmentation; TheLinesSinceML37 reads both, and the
rig's lines of 2026-11-26 (TheRigSinceML37) are version 2's, the host's logs included.
"""
from __future__ import annotations

import gzip
import http.client
import json
import shutil
import tempfile
import threading
import unittest
import uuid
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from coffeecv import timelines as tl

REPO = Path(__file__).resolve().parents[1]
RIG = REPO / "tests" / "fixtures" / "ops3_rig"
DOMAIN = "coffee.test"
PHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1"
DAY = "2026-11-10"


def rid() -> str:
    return uuid.uuid4().hex


def access(request_id: str, request: str, status: int = 200, origin: str = "-", browser: str = PHONE,
           referrer: str = "-", probe: str = "-", day: str = DAY, upstream: str | None = None,
           seconds: float = 21.0) -> str:
    """A front access line, as its log_format writes one (webapp/deploy/coffee-cv-front.nginx.conf.template). Its
    21 s is service()'s 19 s plus a 2 s upload received (D28)."""
    return (f'{day}T12:00:00+00:00 {request_id} {upstream or request_id} {status} "{request}" {seconds:.3f}s 1234 "{origin}" '
            f'"{browser}" "{referrer}" "{probe}"')


def service(request_id: str, day: str = DAY, **fields) -> str:
    """A check service request line for a photo answered, canonicalized."""
    line = {"ts": f"{day}T12:00:00.000+00:00", "kind": "request", "request_id": request_id, "method": "POST",
            "endpoint": "/analyze", "status": 200, "outcome": "relayed", "filename": "IMG_0001.HEIC", "ext": ".heic",
            "format": "heif", "bytes": 3 * 2**20, "canonical": "canonicalized", "read_ms": 20, "check_ms": 1,
            "canonicalize_ms": 2000, "crossing_ms": 9000, "to_headers_ms": 2500, "to_preview_ms": 2600,
            "to_end_ms": 8000, "relayed_bytes": 300000, "total_ms": 19000}
    line.update(fields)
    return json.dumps({k: v for k, v in line.items() if v is not None})


def timeline_line(timeline: dict, day: str = DAY, probe: bool = False) -> str:
    return json.dumps({"ts": f"{day}T12:00:30.000+00:00", "kind": "timeline", "request_id": rid(),
                       **({"probe": "verify"} if probe else {}), "timeline": timeline})


def timeline(request_id: str | None, control: str = "choose_photo", outcome: str = "answered", **fields) -> dict:
    t = {"v": 1, "request_id": request_id, "control": control, "outcome": outcome, "pick_ms": 4000,
         "size_check_ms": 0, "to_preview_ms": 15000, "preview_drawn_ms": 30, "to_answer_ms": 21000,
         "answer_shown_ms": 5, "total_ms": 40000,
         "attempts": [{"request_id": request_id, "status": 200, "connect_ms": 120, "upload_ms": 3000,
                       "headers_ms": 14800}] if request_id else []}
    t.update(fields)
    return {k: v for k, v in t.items() if v is not None or k == "request_id"}


def app(request_id: str) -> str:
    return json.dumps({"ts": f"{DAY}T12:00:20.000+00:00", "level": "INFO", "msg": "request", "request_id": request_id,
                       "endpoint": "/analyze", "status": 200, "latency_ms": 5400, "preview_ms": 2400,
                       "preview_build_ms": 60, "decode_ms": 300, "crop_detect_ms": 1900, "inference_ms": 2900,
                       "verdict": "predicted"})


def yappy(request_id: str) -> str:
    return f'{DAY}T12:00:20+00:00 {request_id} 200 "POST /analyze HTTP/1.1" 9.100s 300000'


def logs(**sources: list[str]) -> dict[str, list[str]]:
    return {name: sources.get(name, []) for name in tl.SOURCES}


def service_v2(request_id: str, **fields) -> str:
    """A check service line since ML-37 (D27): the preview built and sent on the front's clock from the stream's
    opening, the host's first line (the segmentation) from the photo's last byte."""
    return service(request_id, **{"preview_build_ms": 700, "to_preview_ms": 800, "to_segmentation_ms": 2600,
                                  "peak_mb": 380, "swap_mb": 0, **fields})


def app_v2(request_id: str, **fields) -> str:
    """The app's line since ML-37 (D27): the segmentation line's build and when it went out, no preview of its own."""
    line = {"ts": f"{DAY}T12:00:20.000+00:00", "level": "INFO", "msg": "request", "request_id": request_id,
            "endpoint": "/analyze", "status": 200, "latency_ms": 5400, "segmentation_ms": 2400,
            "segmentation_build_ms": 40, "decode_ms": 300, "crop_detect_ms": 1900, "inference_ms": 2900,
            "verdict": "predicted", **fields}
    return json.dumps({k: v for k, v in line.items() if v is not None})


def timeline_v2(request_id: str | None, **fields) -> dict:
    """The page's timeline at version 2 (ML-37 D25): the front's preview first, the host's segmentation after."""
    return timeline(request_id, **{"v": 2, "to_preview_ms": 2100, "preview_drawn_ms": 30, "to_segmentation_ms": 15000,
                                   "segmentation_drawn_ms": 20, **fields})


class OnePhotoJoined(unittest.TestCase):
    """A photo's timeline from the page, the front's two lines, yappy's nginx and the app, joined by its ID (D8)."""

    def setUp(self):
        self.id = rid()
        self.report = tl.build(logs(front_access=[access(self.id, "POST /analyze HTTP/1.1", origin=f"https://{DOMAIN}")],
                                    service=[service(self.id), timeline_line(timeline(self.id))],
                                    app=[app(self.id)], inference_access=[yappy(self.id)]), DOMAIN)

    def step(self, key: str, column: str = "all") -> int | None:
        row = next(r for r in self.report.steps if r["step"] == key)
        return row[column] and row[column]["median"]

    def test_each_step_from_the_line_that_measured_it(self):
        self.assertEqual(len(self.report.photos), 1)
        for key, want in (("17s", 40000 - 4000), ("1", 4000), ("4", 120), ("5", 21000 - 19000), ("7", 1), ("8", 2000), ("9", 9000), ("10", 300),
                          ("11", 1900), ("12", 60), ("15", 2900), ("17", 40000), ("17f", 19000), ("17n", 9100),
                          ("17a", 5400)):
            with self.subTest(step=key):
                self.assertEqual(self.step(key), want)

    def test_the_network_legs_are_one_sides_time_less_the_others(self):
        yappy_received = 9100 - 5400                                           # yappy's nginx, less the app
        self.assertEqual(self.step("9y"), yappy_received)
        # The front, from its connect to the preview going out, less yappy, from its first byte to the preview out.
        self.assertEqual(self.step("13a"), (9000 + 2600) - (yappy_received + 2400))
        # The page's preview, from the attempt's start, less the front's, from the same start: the connection, the
        # upload received at the front, then its read, checks, canonicalization, crossing and wait (D28).
        self.assertEqual(self.step("13b"), (3000 + 15000) - (120 + 2000 + 20 + 1 + 2000 + 9000 + 2600))
        self.assertEqual(self.step("16"), 21000 - 15000)
        self.assertEqual(self.step("16f"), 8000 - 2600)                        # the front's own, preview to end
        self.assertEqual(self.step("16s"), 5)

    def test_an_example_is_selected_at_its_click(self):   # D27: no picker, so the total
        r = rid()
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1")],
                               service=[service(r), timeline_line(timeline(r, control="example", example="x",
                                                                           pick_ms=None, download_ms=900))]), DOMAIN)
        self.assertEqual(next(row for row in report.steps if row["step"] == "17s")["all"]["median"], 40000)

    def test_split_by_control_and_by_canonicalized(self):
        self.assertEqual(self.step("8", "choose_photo"), 2000)
        self.assertIsNone(self.step("8", "camera"))
        self.assertEqual(self.step("8", "canonicalized"), 2000)
        self.assertIsNone(self.step("8", "as_sent"))

    def test_the_days_counts(self):
        day = self.report.days[DAY]
        self.assertEqual((day["by_control"], day["by_format"], day["by_size"], day["timelines"]),
                         ({"choose_photo": 1}, {"heif": 1}, {"1-5 MB": 1}, 1))

    def test_a_photo_view_for_the_page(self):
        view = tl.as_json(self.report)["photos"][0]
        self.assertEqual((view["request_id"], view["filename"], view["control"], view["verdict"]),
                         (self.id, "IMG_0001.HEIC", "choose_photo", "predicted"))
        self.assertEqual([s["step"] for s in view["steps"]], [key for key, _, _ in tl.STEPS])


class TheWaterfall(unittest.TestCase):
    """P11 (D25, D28): each measured step's start and length on the page's clock, from the tap. The front's nginx starts
    when the attempt's connection is up, yappy's nginx when the front's crossing starts, the app when yappy has the
    whole upload."""

    def bars(self, *lines_by_source) -> dict[tuple[str, str], dict]:
        report = tl.build(logs(**dict(lines_by_source)), DOMAIN)
        [photo] = report.photos
        return {(b["step"], b["label"]): b for b in tl.waterfall(photo)}

    def one(self, bars: dict, step: str) -> dict:
        [bar] = [b for (key, _), b in bars.items() if key == step]
        return bar

    def setUp(self):
        self.id = rid()
        self.bars_ = self.bars(("front_access", [access(self.id, "POST /analyze HTTP/1.1")]),
                               ("service", [service(self.id), timeline_line(timeline(self.id))]),
                               ("app", [app(self.id)]), ("inference_access", [yappy(self.id)]))

    def test_the_page_from_the_tap(self):
        b = self.bars_
        sent = 40000 - 21000 - 5      # the browser's "upload sent": the total, less the answer's wait and drawing
        start = sent - 3000           # the attempt's start
        self.assertEqual((self.one(b, "1")["start"], self.one(b, "1")["ms"]), (0, 4000))
        self.assertEqual((self.one(b, "4")["start"], self.one(b, "4")["ms"]), (start, 120))
        self.assertEqual((self.one(b, "5")["start"], self.one(b, "5")["ms"]), (start + 120, 2000))   # at the front
        self.assertEqual(self.one(b, "14")["start"], sent + 15000)
        self.assertEqual((self.one(b, "16s")["start"], self.one(b, "16s")["ms"]), (sent + 21000, 5))
        self.assertEqual((self.one(b, "17")["start"], self.one(b, "17")["ms"]), (0, 40000))
        self.assertEqual({self.one(b, k)["lane"] for k in ("1", "14", "17")}, {"page"})

    def test_the_front_from_the_upload_received_and_yappy_from_the_crossing(self):
        b = self.bars_
        sent = 40000 - 21000 - 5
        front = sent - 3000 + 120 + 2000               # the attempt's start, the connection, the upload at the front
        crossing = front + 20 + 1 + 2000               # the front's read, checks and canonicalization
        self.assertEqual(self.one(b, "17f")["start"], front)
        self.assertEqual(self.one(b, "7")["start"], front + 20)
        self.assertEqual((self.one(b, "9")["start"], self.one(b, "9")["ms"]), (crossing, 9000))
        self.assertEqual((self.one(b, "17n")["start"], self.one(b, "17n")["ms"]), (crossing, 9100))
        app_start = crossing + 9100 - 5400
        self.assertEqual((self.one(b, "17a")["start"], self.one(b, "17a")["ms"]), (app_start, 5400))
        # The app's steps end at its preview going out, classification after it.
        self.assertEqual(self.one(b, "12")["start"] + 60, app_start + 2400)
        self.assertEqual(self.one(b, "11")["start"] + 1900, self.one(b, "12")["start"])
        self.assertEqual(self.one(b, "15")["start"], app_start + 2400)
        # The network legs join one side's end to the other's start.
        preview_left_front = crossing + 9000 + 2600
        self.assertEqual((self.one(b, "13a")["start"], self.one(b, "13a")["ms"]),
                         (app_start + 2400, preview_left_front - (app_start + 2400)))
        self.assertEqual((self.one(b, "13b")["start"], self.one(b, "13b")["ms"]),
                         (preview_left_front, sent + 15000 - preview_left_front))
        self.assertEqual({self.one(b, k)["lane"] for k in ("9y", "13a", "13b")}, {"network-approx"})
        self.assertEqual({self.one(b, k)["lane"] for k in ("4", "5", "9")}, {"network"})   # the wire, measured
        self.assertEqual({self.one(b, k)["lane"] for k in ("10", "15", "17n")}, {"yappy"})

    def test_selected_to_answer_starts_where_the_pick_ends(self):   # D27
        b = self.bars_
        self.assertEqual((self.one(b, "17s")["start"], self.one(b, "17s")["ms"]), (4000, 36000))

    def test_a_busy_retry_draws_each_attempt_in_turn(self):
        first, last = rid(), rid()
        t = timeline(last, attempts=[{"request_id": first, "status": 503, "upload_ms": 1000, "headers_ms": 200,
                                      "wait_ms": 3000},
                                     {"request_id": last, "status": 200, "upload_ms": 2000}],
                     total_ms=None, to_answer_ms=None)
        b = self.bars(("front_access", [access(first, "POST /analyze HTTP/1.1", 503), access(last, "POST /analyze HTTP/1.1")]),
                      ("service", [service(first, status=503, outcome="busy"), service(last), timeline_line(t)]))
        pick = 4000
        self.assertEqual(b[("5", "upload, the browser's event, attempt 1 of 2")]["start"], pick)
        self.assertEqual(b[("6", "busy waits (page), attempt 1 of 2")]["start"], pick + 1000 + 200)
        # No total: the last attempt follows the first's wait; its upload is the front's, 2 s.
        last_upload = b[("5", "upload, received at the front, attempt 2 of 2")]
        self.assertEqual((last_upload["start"], last_upload["ms"]), (pick + 1000 + 200 + 3000, 2000))

    def test_a_late_upload_event_moves_nothing(self):   # D28
        # The owner's photo 6be4c9a3 (2026-11-09, Android Chrome, Choose Photo, a 2.5 MB JPEG), its lines' own numbers:
        # the browser's "upload sent" came 2 ms before the answer's status, which the front sent 18.1 s after its start;
        # the front's nginx took 26.052 s, its check service 24.240 s, so the upload reached the front in 1.8 s.
        r = rid()
        t = timeline(r, pick_ms=7005, size_check_ms=0, to_preview_ms=728, preview_drawn_ms=79, to_answer_ms=6108,
                     answer_shown_ms=3, total_ms=33955,
                     attempts=[{"request_id": r, "status": 200, "connect_ms": 502, "upload_ms": 20836, "headers_ms": 2}])
        app_line = json.dumps({"ts": f"{DAY}T12:00:20.000+00:00", "msg": "request", "request_id": r, "latency_ms": 11948,
                               "preview_ms": 5807, "decode_ms": 3790, "crop_detect_ms": 1823, "preview_build_ms": 177,
                               "inference_ms": 5885})
        b = self.bars(("front_access", [access(r, "POST /analyze HTTP/1.1", seconds=26.052)]),
                      ("service", [service(r, read_ms=1, check_ms=1, canonicalize_ms=4532, crossing_ms=4968,
                                           to_headers_ms=8598, to_preview_ms=8952, to_end_ms=14735, total_ms=24240),
                                   timeline_line(t)]),
                      ("app", [app_line]), ("inference_access", [f'{DAY}T12:00:20+00:00 {r} 200 "POST /analyze" 19.209s 1']))
        end = lambda k: self.one(b, k)["start"] + self.one(b, k)["ms"]   # noqa: E731
        sent_by_browser = 33955 - 6108 - 3                     # 27844: the page's own clock, from its total
        start = sent_by_browser - 20836                        # 7008: the attempt's start, 3 ms after the pick
        front = start + 502 + (26052 - 24240)                  # the connection, then the upload at the front
        self.assertEqual(self.one(b, "17f")["start"], front)
        upload = self.one(b, "5")
        self.assertEqual((upload["start"], upload["ms"], end("5"), upload["lane"]), (start + 502, 1812, front, "network"))
        # Every host's bar ends by the page's last moment, and the network legs are not negative.
        self.assertLessEqual(end("17n"), 33955)
        self.assertLessEqual(end("17a"), end("17n"))
        self.assertGreaterEqual(self.one(b, "13a")["ms"], 0)
        self.assertGreaterEqual(self.one(b, "13b")["ms"], 0)
        self.assertEqual(end("13b"), self.one(b, "14")["start"])   # the preview reaches the page as it starts drawing
        self.assertEqual(end("13a"), self.one(b, "13b")["start"])
        self.assertLessEqual(end("17f"), end("16s"))                # the front's last byte, before the answer shows
        self.assertEqual(self.one(b, "13b")["ms"], 796)
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1", seconds=26.052)],
                               service=[service(r, total_ms=24240), timeline_line(t)]), DOMAIN)
        self.assertEqual(tl.as_json(report)["photos"][0]["upload_event_ms"], 20836)   # kept, shown as the browser's

    def test_an_early_upload_event_moves_nothing_either(self):   # D28
        # The owner's photo 12a0792b: 2.2 MB "sent" in 102 ms, into the browser's own buffers; the front took 1.1 s.
        r = rid()
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1", seconds=24.313)],
                               service=[service(r, total_ms=23182),
                                        timeline_line(timeline(r, attempts=[{"request_id": r, "status": 200,
                                                                             "upload_ms": 102}]))]), DOMAIN)
        self.assertEqual(next(row for row in report.steps if row["step"] == "5")["all"]["median"], 24313 - 23182)

    def test_a_photo_without_a_timeline_starts_at_the_front(self):
        photo = rid()
        b = self.bars(("service", [service(photo)]))
        self.assertEqual(self.one(b, "17f")["start"], 0)
        self.assertNotIn("page", {bar["lane"] for bar in b.values()})

    def test_it_is_in_the_photos_view(self):
        report = tl.build(logs(service=[service(self.id), timeline_line(timeline(self.id))],
                               front_access=[access(self.id, "POST /analyze HTTP/1.1")]), DOMAIN)
        view = tl.as_json(report)["photos"][0]
        self.assertEqual(view["waterfall"], tl.waterfall(report.photos[0]))
        self.assertEqual(view["waterfall"], sorted(view["waterfall"], key=lambda bar: bar["start"]))


class TheLinesSinceML37(unittest.TestCase):
    """ML-37 D25, D27: the front's preview, the host's segmentation, the page's timeline at version 2; one request's
    three lines for an answer, an answer with no preview (D23) and a refusal after the preview (D26)."""

    def report(self, service_line: str, app_line: str | None, page: dict) -> tl.Report:
        self.id = json.loads(service_line)["request_id"]
        return tl.build(logs(front_access=[access(self.id, "POST /analyze HTTP/1.1")],
                             service=[service_line, timeline_line(page)],
                             app=[app_line] if app_line else [], inference_access=[yappy(self.id)]), DOMAIN)

    @staticmethod
    def steps(report: tl.Report) -> dict:
        [photo] = report.photos
        return {key: measure(photo) for key, _, measure in tl.STEPS}

    def test_an_answer(self):
        r = rid()
        report = self.report(service_v2(r), app_v2(r), timeline_v2(r))
        s = self.steps(report)
        front_start = 120 + (21000 - 19000)   # the connection, then the upload at the front (D28)
        self.assertEqual({k: s[k] for k in ("8p", "12s", "14", "14s")},
                         {"8p": 700, "12s": 40, "14": 30, "14s": 20})
        # The preview, from the front to the page: the page's arrival from the attempt's start, less the front's, from
        # the same start: its read, checks and canonicalization, then the preview on its own clock.
        self.assertEqual(s["13p"], (3000 + 2100) - (front_start + 20 + 1 + 2000 + 800))
        # The segmentation: yappy to the front, a round trip, then the front to the page.
        self.assertEqual(s["13s"], (9000 + 2600) - ((9100 - 5400) + 2400))
        self.assertEqual(s["13t"], (3000 + 15000) - (front_start + 20 + 1 + 2000 + 9000 + 2600))
        self.assertEqual((s["16"], s["16f"]), (21000 - 15000, 8000 - 2600))   # from the host's first line
        # Version 1's preview steps are the host's: none here.
        self.assertEqual((s["12"], s["13a"], s["13b"]), (None, None, None))
        self.assertEqual(report.failures["front"], {})

    def test_its_waterfall_joins_each_leg_to_the_next(self):
        r = rid()
        [photo] = self.report(service_v2(r), app_v2(r), timeline_v2(r)).photos
        bars = {b["step"]: b for b in tl.waterfall(photo)}
        end = lambda k: bars[k]["start"] + bars[k]["ms"]   # noqa: E731
        crossing = bars["9"]["start"]
        self.assertEqual((bars["8p"]["start"], bars["8p"]["lane"]), (crossing, "front"))   # beside the crossing
        self.assertEqual(bars["13p"]["start"], crossing + 800)
        self.assertEqual(end("13p"), bars["14"]["start"])     # the preview reaches the page as it starts drawing
        self.assertEqual(end("13s"), bars["13t"]["start"])
        self.assertEqual(end("13t"), bars["14s"]["start"])    # and the segmentation
        self.assertEqual(end("12s"), bars["13s"]["start"])
        self.assertEqual({bars[k]["lane"] for k in ("13p", "13s", "13t")}, {"network-approx"})
        self.assertNotIn("12", bars)
        self.assertNotIn("13a", bars)

    def test_an_answer_with_no_preview(self):   # D23: a gap in the steps, and counted among the front's failures
        r = rid()
        report = self.report(service_v2(r, preview_build_ms=None, to_preview_ms=None,
                                        preview_error="MemoryError: no room"),
                             app_v2(r), timeline_v2(r, to_preview_ms=None, preview_drawn_ms=None))
        s = self.steps(report)
        self.assertEqual((s["8p"], s["13p"], s["14"]), (None, None, None))
        self.assertEqual(s["13t"], (3000 + 15000) - (120 + 2000 + 20 + 1 + 2000 + 9000 + 2600))
        self.assertEqual(report.photos[0].outcome, "answered")
        self.assertEqual(report.failures["front"], {"preview_not_made": 1})
        self.assertEqual(report.front_failures_by_day, {DAY: {"preview_not_made": 1}})
        self.assertEqual(tl.as_json(report)["photos"][0]["preview_error"], "MemoryError: no room")
        self.assertIn("preview_not_made 1", tl.summary(report))

    def test_a_refusal_after_the_preview(self):   # D26: the stream's 200, the host's status, the outcome's word
        r = rid()
        report = self.report(service_v2(r, upstream_status=503, outcome="busy", to_segmentation_ms=None,
                                        to_end_ms=None, relayed_bytes=None),
                             None, timeline_v2(r, outcome="busy", to_segmentation_ms=None, segmentation_drawn_ms=None,
                                               to_answer_ms=None, answer_shown_ms=None))
        s = self.steps(report)
        self.assertEqual((s["8p"], s["14"]), (700, 30))
        self.assertEqual((s["13s"], s["13t"], s["14s"], s["16"], s["16f"]), (None,) * 5)
        self.assertEqual(report.failures, {"page": {"busy": 1}, "front": {"busy": 1}})

    def test_the_page_places_every_step(self):   # each step in a group of the step table, and coloured by its lane
        import re
        groups = re.search(r"const GROUPS = (\[.*?\]\]\]);", tl.PAGE, re.S)[1]
        lanes = "".join(re.findall(r"for \(const k of (\[[^\]]*\])\) LANE\[k\]", tl.PAGE))
        for key, _, _ in tl.STEPS:
            with self.subTest(step=key):
                self.assertIn(f"'{key}'", groups)
                self.assertIn(f"'{key}'", lanes)

    def test_a_version_1_line_beside_them(self):   # the front's logs keep the lines from before the release (D25)
        old, new = rid(), rid()
        report = tl.build(logs(front_access=[access(old, "POST /analyze HTTP/1.1"), access(new, "POST /analyze HTTP/1.1")],
                               service=[service(old), timeline_line(timeline(old)),
                                        service_v2(new), timeline_line(timeline_v2(new))],
                               app=[app(old), app_v2(new)]), DOMAIN)
        self.assertEqual(sorted(p.timeline["v"] for p in report.photos), [1, 2])
        by = {p.request_id: {key: measure(p) for key, _, measure in tl.STEPS} for p in report.photos}
        self.assertEqual((by[old]["12"], by[old]["8p"], by[old]["12s"]), (60, None, None))
        self.assertEqual((by[new]["12"], by[new]["8p"], by[new]["12s"]), (None, 700, 40))
        self.assertEqual((by[old]["16f"], by[new]["16f"]), (8000 - 2600, 8000 - 2600))


class TheLinesSinceTheQueue(unittest.TestCase):
    """OPS-8 D19: the check service's line of a photo that waited, first for the canonicalizer, then in the queue, with
    the estimate it was given at admission; and its two new outcomes, a full queue and a visitor who left."""

    report = TheLinesSinceML37.report
    steps = staticmethod(TheLinesSinceML37.steps)

    def queued(self, r: str, **fields) -> str:
        return service_v2(r, **{"queue_places_free": 9, "ahead_at_entry": 1, "eta_s_at_entry": 30,
                                "canonicalize_wait_ms": 500, "queue_wait_ms": 20000, **fields})

    def test_its_waits_and_its_estimate(self):
        r = rid()
        s = self.steps(self.report(self.queued(r), app_v2(r), timeline_v2(r, to_segmentation_ms=35500)))
        self.assertEqual((s["8w"], s["8q"]), (500, 20000))
        # D36: the estimate at admission stays in the line but is no longer R5's error; that is the page's (8e), and a
        # version 2 timeline has no progress line to measure it from.
        self.assertIsNone(s["8e"])
        front_start = 120 + (21000 - 19000)
        # The segmentation reaches the front after both waits, not before them.
        self.assertEqual(s["13t"], (3000 + 35500) - (front_start + 20 + 1 + 500 + 2000 + 20000 + 9000 + 2600))
        self.assertEqual(s["13p"], (3000 + 2100) - (front_start + 20 + 1 + 500 + 2000 + 800))

    def test_its_waterfall_waits_then_crosses(self):
        r = rid()
        [photo] = self.report(self.queued(r), app_v2(r), timeline_v2(r)).photos
        bars = {b["step"]: b for b in tl.waterfall(photo)}
        end = lambda k: bars[k]["start"] + bars[k]["ms"]   # noqa: E731
        self.assertEqual(end("7"), bars["8w"]["start"])
        self.assertEqual(end("8w"), bars["8"]["start"])
        self.assertEqual(end("8"), bars["8q"]["start"])
        self.assertEqual(bars["8p"]["start"], end("8"))   # the preview, made as the wait begins
        self.assertEqual(end("8q"), bars["9"]["start"])
        self.assertEqual({bars[k]["lane"] for k in ("8w", "8q")}, {"front"})

    def test_a_line_from_before_the_queue_has_no_waits(self):
        r = rid()
        s = self.steps(self.report(service_v2(r), app_v2(r), timeline_v2(r)))
        self.assertEqual((s["8w"], s["8q"], s["8e"]), (None, None, None))

    def test_a_full_queue_and_a_visitor_who_left_are_the_fronts_failures(self):
        full, left = rid(), rid()
        report = tl.build(logs(front_access=[access(full, "POST /analyze HTTP/1.1", status=503),
                                             access(left, "POST /analyze HTTP/1.1")],
                               service=[service(full, status=503, outcome="queue_full", queue_places_free=0),
                                        self.queued(left, outcome="left_queue", left_stage="queued",
                                                    crossing_ms=None, to_end_ms=None)]), DOMAIN)
        self.assertEqual(report.failures["front"], {"queue_full": 1, "left_queue (queued)": 1})
        self.assertIn("left_queue (queued) 1", tl.summary(report))


def timeline_v3(request_id: str | None, **fields) -> dict:
    """The page's timeline at version 3 (OPS-8 D16, D19): held 9 s in the browser while the queue was full, then one
    photo ahead in the queue, then its turn."""
    return timeline_v2(request_id, **{"v": 3, "place_wait_ms": 9000, "to_segmentation_ms": 35500,
                                      "progress": [{"stage": "queued", "ahead": 1, "eta_s": 30, "at_ms": 2200},
                                                   {"stage": "crossing", "eta_s": 11, "at_ms": 22400},
                                                   {"stage": "classifying", "eta_s": 4, "at_ms": 31400}],
                                      **fields})


class TheTimelineSinceTheQueue(unittest.TestCase):
    """OPS-8 D19, D26: the page's timeline at version 3, read beside versions 1 and 2: its wait for a place in the
    browser, the progress lines it got, and a photo its visitor cancelled."""

    report = TheLinesSinceML37.report
    steps = staticmethod(TheLinesSinceML37.steps)

    def test_read_beside_versions_1_and_2(self):
        v1, v2, v3 = rid(), rid(), rid()
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1") for r in (v1, v2, v3)],
                               service=[service(v1), timeline_line(timeline(v1)), service_v2(v2),
                                        timeline_line(timeline_v2(v2)), service_v2(v3), timeline_line(timeline_v3(v3))],
                               app=[app(v1), app_v2(v2), app_v2(v3)]), DOMAIN)
        self.assertEqual(sorted(p.timeline["v"] for p in report.photos), [1, 2, 3])
        by = {p.request_id: {key: measure(p) for key, _, measure in tl.STEPS} for p in report.photos}
        self.assertEqual((by[v1]["6p"], by[v2]["6p"], by[v3]["6p"]), (None, None, 9000))
        self.assertEqual(report.flagged["malformed"], 0)

    def test_its_wait_for_a_place_comes_before_the_upload(self):
        r = rid()
        [photo] = self.report(service_v2(r), app_v2(r), timeline_v3(r, total_ms=None, to_answer_ms=None)).photos
        bars = {b["step"]: b for b in tl.waterfall(photo)}
        self.assertEqual((bars["6p"]["start"], bars["6p"]["ms"], bars["6p"]["lane"]), (4000 + 0, 9000, "page"))
        # No total: the upload follows the wait, the front's 2 s after the connection's 120 ms.
        self.assertEqual(bars["5"]["start"], 4000 + 9000 + 120)

    def test_its_progress_lines_in_the_photos_view(self):
        r = rid()
        [view] = tl.as_json(self.report(service_v2(r), app_v2(r), timeline_v3(r)))["photos"]
        self.assertEqual(view["progress"], "queued, 1 ahead, about 30 s, at 2.2 s; crossing, about 11 s, at 22.4 s; "
                                           "classifying, about 4 s, at 31.4 s")
        [view] = tl.as_json(self.report(service_v2(r), app_v2(r), timeline_v2(r)))["photos"]
        self.assertIsNone(view["progress"])

    def test_r5s_error_is_the_answers_arrival_against_the_first_lines_estimate(self):   # D36
        """The visitor's own measure: the answer came 40 s after the upload was sent, the first progress line at 2.2 s
        said about 30 s, so it came 7.8 s later than that line said."""
        r = rid()
        s = self.steps(self.report(service_v2(r, eta_s_at_entry=10), app_v2(r), timeline_v3(r, to_answer_ms=40000)))
        self.assertEqual(s["8e"], 7800)

    def test_no_error_without_a_progress_line_or_an_answer(self):   # D36
        r = rid()
        for fields in ({"progress": None}, {"outcome": "cancelled", "to_answer_ms": None}):
            with self.subTest(**fields):
                s = self.steps(self.report(service_v2(r), app_v2(r), timeline_v3(r, **fields)))
                self.assertIsNone(s["8e"])

    def test_r5s_error_by_the_first_lines_stage(self):   # D36: a queued first line and a crossing one, apart
        queued, crossing = rid(), rid()
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1") for r in (queued, crossing)],
                               service=[service_v2(queued), timeline_line(timeline_v3(queued, to_answer_ms=40000)),
                                        service_v2(crossing), timeline_line(timeline_v3(crossing, to_answer_ms=9000,
                                            progress=[{"stage": "crossing", "eta_s": 8, "at_ms": 300}]))],
                               app=[app_v2(queued), app_v2(crossing)]), DOMAIN)
        text = tl.summary(report)
        self.assertIn("R5 (D36): the answer's arrival less the first progress line's estimate, ms: median/p90 (photos),"
                      " by that line's stage", text)
        self.assertIn("first line queued 7800/7800 (1), crossing 700/700 (1)", text)

    def test_a_cancelled_photo_is_the_pages_failure(self):   # D26: in the queue, or before the upload
        queued = rid()
        report = tl.build(logs(front_access=[access(queued, "POST /analyze HTTP/1.1")],
                               service=[service_v2(queued, outcome="left_queue", left_stage="queued", crossing_ms=None,
                                                   to_end_ms=None),
                                        timeline_line(timeline_v3(queued, outcome="cancelled", progress=[
                                            {"stage": "queued", "ahead": 3, "eta_s": 50, "at_ms": 2200}])),
                                        timeline_line(timeline_v3(None, outcome="cancelled", attempts=[],
                                                                  progress=None))]), DOMAIN)
        self.assertEqual(report.failures["page"], {"cancelled": 2})
        self.assertEqual(report.failures["front"], {"left_queue (queued)": 1})


def timeline_v4(request_id: str | None, **fields) -> dict:
    """The page's timeline at version 4 (OPS-30 D7, D11): from admission two photos ahead at the canonicalizer, then its
    canonicalization, one photo ahead in the queue, then its turn."""
    return timeline_v3(request_id, **{"v": 4, "progress": [
        {"stage": "waiting_to_canonicalize", "ahead": 2, "eta_s": 45, "at_ms": 1500},
        {"stage": "canonicalizing", "eta_s": 38, "at_ms": 9800},
        {"stage": "queued", "ahead": 1, "eta_s": 30, "at_ms": 14200},
        {"stage": "crossing", "eta_s": 11, "at_ms": 22400},
        {"stage": "classifying", "eta_s": 4, "at_ms": 31400}], **fields})


class TheTimelineFromAdmission(unittest.TestCase):
    """OPS-30 D11: the page's timeline at version 4, its progress lines from admission, read beside versions 1 to 3."""

    report = TheLinesSinceML37.report
    steps = staticmethod(TheLinesSinceML37.steps)

    def test_read_beside_versions_1_to_3(self):
        v1, v2, v3, v4 = rid(), rid(), rid(), rid()
        report = tl.build(logs(front_access=[access(r, "POST /analyze HTTP/1.1") for r in (v1, v2, v3, v4)],
                               service=[service(v1), timeline_line(timeline(v1)), service_v2(v2),
                                        timeline_line(timeline_v2(v2)), service_v2(v3), timeline_line(timeline_v3(v3)),
                                        service_v2(v4), timeline_line(timeline_v4(v4))],
                               app=[app(v1), app_v2(v2), app_v2(v3), app_v2(v4)]), DOMAIN)
        self.assertEqual(sorted(p.timeline["v"] for p in report.photos), [1, 2, 3, 4])
        self.assertEqual(report.flagged["malformed"], 0)

    def test_its_progress_lines_in_the_photos_view(self):
        r = rid()
        [view] = tl.as_json(self.report(service_v2(r), app_v2(r), timeline_v4(r)))["photos"]
        self.assertEqual(view["progress"], "waiting_to_canonicalize, 2 ahead, about 45 s, at 1.5 s; canonicalizing, "
                                           "about 38 s, at 9.8 s; queued, 1 ahead, about 30 s, at 14.2 s; crossing, "
                                           "about 11 s, at 22.4 s; classifying, about 4 s, at 31.4 s")

    def test_a_wait_for_the_canonicalizer_with_none_ahead(self):   # its holder gone from the queue
        r = rid()
        [view] = tl.as_json(self.report(service_v2(r), app_v2(r), timeline_v4(r, progress=[
            {"stage": "waiting_to_canonicalize", "ahead": 0, "eta_s": 12, "at_ms": 900}])))["photos"]
        self.assertEqual(view["progress"], "waiting_to_canonicalize, 0 ahead, about 12 s, at 0.9 s")

    def test_r5s_error_by_the_first_lines_stage(self):   # OPS-8 D36: the first line is now admission's
        waiting, canonicalizing = rid(), rid()
        report = tl.build(logs(
            front_access=[access(r, "POST /analyze HTTP/1.1") for r in (waiting, canonicalizing)],
            service=[service_v2(waiting), timeline_line(timeline_v4(waiting, to_answer_ms=50000)),
                     service_v2(canonicalizing), timeline_line(timeline_v4(canonicalizing, to_answer_ms=14000, progress=[
                         {"stage": "canonicalizing", "eta_s": 15, "at_ms": 400}]))],
            app=[app_v2(waiting), app_v2(canonicalizing)]), DOMAIN)
        self.assertIn("first line waiting_to_canonicalize 3500/3500 (1), canonicalizing -1400/-1400 (1)",
                      tl.summary(report))

    def test_the_answer_after_the_hosts_first_line_counts_from_the_segmentation(self):
        """Step 16: since version 2 the host's first line on the page is the segmentation, the preview being the
        front's, at versions 3 and 4 too: the answer at 38 s, the segmentation at 35.5 s, the preview at 2.1 s."""
        for version in (3, 4):
            with self.subTest(v=version):
                r = rid()
                page = (timeline_v3 if version == 3 else timeline_v4)(r, to_answer_ms=38000)
                self.assertEqual(self.steps(self.report(service_v2(r), app_v2(r), page))["16"], 2500)


class ThePageFiltersInTheBrowser(unittest.TestCase):
    """P11 (D25): the page gets everything since the release, each count with its day, and recounts in the browser."""

    def test_counts_not_of_a_photo_carry_their_day(self):
        other, later = rid(), rid()
        report = tl.build(logs(
            front_access=[access(other, "POST /analyze HTTP/1.1", origin="https://other.example"),
                          access(later, "POST /analyze HTTP/1.1", origin="https://other.example", day="2026-11-11")],
            service=[service(other, status=503, outcome="busy"), service(later, day="2026-11-11", status=413,
                                                                         outcome="too_large"),
                     timeline_line(timeline(None, outcome="refused_on_page"), day="2026-11-11")]), DOMAIN)
        data = tl.as_json(report)
        self.assertEqual(data["origins_by_day"], {DAY: {"https://other.example": 1},
                                                  "2026-11-11": {"https://other.example": 1}})
        self.assertEqual(data["front_failures_by_day"], {DAY: {"busy": 1}, "2026-11-11": {"too_large": 1}})
        self.assertEqual([(e["day"], e["outcome"]) for e in data["flagged"]["unverifiable"]],
                         [("2026-11-11", "refused_on_page")])

    def test_serve_takes_no_period(self):
        with mock.patch.object(tl, "serve") as served, redirect_stdout(StringIO()):
            tl.main(["serve", "--from-dir", str(RIG), "--domain", DOMAIN])
        report = served.call_args[0][0]
        self.assertEqual(len(report.photos), 6 + 3)   # the rig's two days: 2026-11-09's and 2026-11-26's
        with self.assertRaises(SystemExit), redirect_stdout(StringIO()), mock.patch("sys.stderr", StringIO()):
            tl.main(["serve", "--from-dir", str(RIG), "--domain", DOMAIN, "--since", "2026-11-10"])


class WhatCounts(unittest.TestCase):
    """D17's layer 4: a timeline counts when its ID is a real /analyze request, the first per ID; D14, D20."""

    def test_forged_duplicate_and_idless_timelines_are_flagged_not_counted(self):
        real, page_load, invented = rid(), rid(), rid()
        report = tl.build(logs(
            front_access=[access(real, "POST /analyze HTTP/1.1"), access(page_load, "GET / HTTP/1.1")],
            service=[service(real),
                     timeline_line(timeline(real)),
                     timeline_line(timeline(real, control="camera")),            # a second for the same ID
                     timeline_line(timeline(invented)),                          # an ID no host knows
                     timeline_line(timeline(page_load)),                         # a real ID, but a page load's
                     timeline_line(timeline(None, outcome="refused_on_page")),   # no ID
                     json.dumps({"ts": f"{DAY}T12:00:00.000+00:00", "kind": "timeline", "request_id": rid(),
                                 "timeline": {"v": 1, "control": "<script>"}})]), DOMAIN)
        [photo] = report.photos
        self.assertEqual(photo.timeline["control"], "choose_photo", "the first timeline for the ID counts")
        f = report.flagged
        self.assertEqual((len(f["suspicious"]), len(f["unverified"]), len(f["unverifiable"]), f["malformed"]),
                         (1, 2, 1, 1))
        self.assertEqual(report.failures["page"], {"refused_on_page": 1})

    def test_the_deploys_own_requests_are_left_out(self):   # D14
        probe, real = rid(), rid()
        report = tl.build(logs(
            front_access=[access(probe, "POST /analyze HTTP/1.1", probe="verify"), access(rid(), "GET / HTTP/1.1",
                                                                                        probe="verify"),
                          access(real, "POST /analyze HTTP/1.1")],
            service=[service(probe, probe="verify"), timeline_line(timeline(probe), probe=True), service(real)]),
            DOMAIN)
        self.assertEqual([p.request_id for p in report.photos], [real])
        self.assertEqual(report.days[DAY]["page_loads"], 0)
        self.assertGreaterEqual(report.probes, 2)

    def test_a_busy_retrys_earlier_attempts_are_not_photos(self):
        first, last = rid(), rid()
        t = timeline(last, attempts=[{"request_id": first, "status": 503, "wait_ms": 3000},
                                     {"request_id": last, "status": 200, "upload_ms": 2000}])
        report = tl.build(logs(front_access=[access(first, "POST /analyze HTTP/1.1", 503),
                                             access(last, "POST /analyze HTTP/1.1")],
                               service=[service(first, status=503, outcome="busy"), service(last),
                                        timeline_line(t)]), DOMAIN)
        self.assertEqual([p.request_id for p in report.photos], [last])
        self.assertEqual(next(r for r in report.steps if r["step"] == "6")["all"]["median"], 3000)

    def test_a_photo_the_fronts_nginx_refused_is_counted_with_its_timeline(self):   # busy at the gate, offline
        first, last, offline = rid(), rid(), rid()
        busy = timeline(last, outcome="busy", attempts=[{"request_id": first, "status": 503, "wait_ms": 3000},
                                                        {"request_id": last, "status": 503}])
        report = tl.build(logs(front_access=[access(first, "POST /analyze HTTP/1.1", 503, upstream="-"),
                                             access(last, "POST /analyze HTTP/1.1", 503, upstream="-"),
                                             access(offline, "POST /analyze HTTP/1.1", 503, upstream="-")],
                               service=[timeline_line(busy), timeline_line(timeline(offline, outcome="offline"))]),
                          DOMAIN)
        self.assertEqual(sorted(p.outcome for p in report.photos), ["busy", "offline"])
        self.assertEqual(report.failures["page"], {"busy": 1, "offline": 1})
        self.assertEqual(report.days[DAY]["by_control"], {"choose_photo": 2})
        self.assertEqual(sorted(p.service.get("outcome") for p in report.photos), ["refused at the front's nginx"] * 2)

    def test_a_photo_no_page_reported_is_counted_without_a_timeline(self):   # R4: an agent, or a lost beacon
        report = tl.build(logs(service=[service(rid())]), DOMAIN)
        self.assertEqual(report.days[DAY]["by_control"], {"no timeline": 1})
        self.assertEqual(report.days[DAY]["timelines"], 0)

    def test_lines_from_before_the_release_are_skipped(self):   # D20: no browser, no referrer, no marker
        old = f'{DAY}T12:00:00+00:00 {rid()} - 200 "GET / HTTP/1.1" 0.001s 1234 "-"'
        report = tl.build(logs(front_access=[old]), DOMAIN)
        self.assertEqual(report.days, {})

    def test_page_loads_by_people_and_crawlers_and_where_they_came_from(self):
        report = tl.build(logs(front_access=[
            access(rid(), "GET / HTTP/1.1", referrer="https://www.google.com/search?q=coffee+origin"),
            access(rid(), "GET /index.html HTTP/1.1", referrer=f"https://{DOMAIN}/"),
            access(rid(), "GET /?utm=x HTTP/1.1", status=304),
            access(rid(), "GET / HTTP/1.1", browser="Mozilla/5.0 (compatible; Googlebot/2.1)"),
            access(rid(), "GET / HTTP/1.1", browser="-"),
            access(rid(), "GET /llms.txt HTTP/1.1"),
            access(rid(), "GET / HTTP/1.1", status=404)]), DOMAIN)
        day = report.days[DAY]
        self.assertEqual((day["page_loads"], day["crawler_loads"], day["referrers"]),
                         (3, 2, {"www.google.com": 1}))

    def test_other_sites_calls_by_origin(self):
        report = tl.build(logs(front_access=[
            access(rid(), "POST /analyze HTTP/1.1", origin="https://other.example"),
            access(rid(), "POST /analyze HTTP/1.1", origin="https://other.example"),
            access(rid(), "POST /analyze HTTP/1.1", origin=f"https://{DOMAIN}"),
            access(rid(), "POST /analyze HTTP/1.1")]), DOMAIN)
        self.assertEqual(report.origins, {"https://other.example": 2})

    def test_a_period(self):
        report = tl.build(logs(service=[service(rid(), day="2026-11-10"), service(rid(), day="2026-11-12")]), DOMAIN,
                          since="2026-11-11", until="2026-11-30")
        self.assertEqual(list(report.days), ["2026-11-12"])

    def test_percentiles_by_nearest_rank(self):   # the page's stat() is the same; P11's browser check holds them equal
        self.assertEqual(tl._stat(list(range(1, 101))), {"n": 100, "median": 50, "p90": 90, "p95": 95, "p99": 99})
        self.assertEqual(tl._stat([5, 1, 3]), {"n": 3, "median": 3, "p90": 5, "p95": 5, "p99": 5})
        self.assertIsNone(tl._stat([]))

    def test_dropped_timelines_are_summed(self):
        report = tl.build(logs(service=[service(rid(), timelines_dropped=40), service(rid(), timelines_dropped=2)]),
                          DOMAIN)
        self.assertEqual(report.dropped, 42)


class WhatAVisitorSentIsText(unittest.TestCase):
    """D17's layer 5: printed without control characters, shown as text."""

    EVIL = "<img src=x onerror=alert(1)>\x1b[31m‮\r\nX"

    def setUp(self):
        photo = rid()
        self.report = tl.build(logs(
            front_access=[access(rid(), "GET / HTTP/1.1", referrer=f"https://{self.EVIL}.example/"),
                          access(photo, "POST /analyze HTTP/1.1", origin=f"https://{self.EVIL}")],
            service=[service(photo, filename=self.EVIL, format=self.EVIL)]), DOMAIN)

    def test_the_summary_has_no_control_characters(self):
        text = tl.summary(self.report)
        self.assertFalse(any(ord(ch) < 32 and ch != "\n" or 0x7f <= ord(ch) < 0xa0 or ch == "‮" for ch in text))
        self.assertIn("<img src=x onerror=alert(1)>", text, "shown as it was, as text")
        self.assertIn("(unreadable)", text, "a referrer no URL parser reads")

    def test_the_page_builds_with_text_only(self):
        self.assertNotIn("innerHTML", tl.PAGE)
        self.assertNotIn("insertAdjacentHTML", tl.PAGE)
        self.assertNotIn("document.write", tl.PAGE)
        view = tl.as_json(self.report)["photos"][0]
        self.assertNotIn("\x1b", view["filename"])

    def test_served_on_loopback_with_its_data_apart_from_its_page(self):
        server = tl.make_server(self.report, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        self.addCleanup(conn.close)
        conn.request("GET", "/")
        resp = conn.getresponse()
        page = resp.read().decode()
        self.assertEqual((resp.status, page), (200, tl.PAGE))
        self.assertIn("default-src 'self'", resp.getheader("Content-Security-Policy"))
        conn.request("GET", "/report.json")
        resp = conn.getresponse()
        data = json.loads(resp.read())
        self.assertEqual(resp.getheader("Content-Type"), "application/json")
        self.assertEqual(len(data["photos"]), 1)
        conn.request("GET", "/anything-else")
        resp = conn.getresponse()
        resp.read()
        self.assertEqual(resp.status, 404)


class ReloadFromThePage(unittest.TestCase):
    """P11 (D26): the page's "Reload logs" reads the hosts again; only the page can ask, on a loopback name only."""

    def setUp(self):
        self.reads = [tl.build(logs(service=[service(rid())]), DOMAIN),
                      tl.build(logs(service=[service(rid()), service(rid())]), DOMAIN)]
        self.fail = False

        def reload():
            if self.fail:
                raise OSError("ssh: connect to host webproxy-deploy port 22: \x1b[31mrefused")
            return self.reads[1]
        server = tl.make_server(self.reads[0], "127.0.0.1", 0, reload=reload)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]

    def ask(self, method: str, path: str, headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(conn.close)
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read()

    def photos(self) -> int:
        return len(json.loads(self.ask("GET", "/report.json")[1])["photos"])

    def test_a_reload_swaps_the_data_in(self):
        self.assertEqual(self.photos(), 1)
        status, body = self.ask("POST", "/reload", {tl.RELOAD_HEADER: "1"})
        self.assertEqual((status, json.loads(body)), (200, {"photos": 2}))
        self.assertEqual(self.photos(), 2)
        self.assertIn("read_at", json.loads(self.ask("GET", "/report.json")[1]))

    def test_only_the_page_can_ask(self):   # another site's form or fetch cannot add the header without a preflight
        self.assertEqual(self.ask("POST", "/reload")[0], 403)
        self.assertEqual(self.photos(), 1)

    def test_only_on_a_loopback_name(self):   # a site that points its own name at this machine reads nothing
        self.assertEqual(self.ask("GET", "/report.json", {"Host": "evil.example:8766"})[0], 421)
        self.assertEqual(self.ask("POST", "/reload", {"Host": "evil.example", tl.RELOAD_HEADER: "1"})[0], 421)
        self.assertEqual(self.ask("GET", "/", {"Host": f"localhost:{self.port}"})[0], 200)

    def test_a_failed_read_keeps_the_data_and_says_why(self):
        self.fail = True
        status, body = self.ask("POST", "/reload", {tl.RELOAD_HEADER: "1"})
        self.assertEqual(status, 502)
        self.assertIn("refused", json.loads(body)["error"])
        self.assertNotIn("\x1b", json.loads(body)["error"])
        self.assertEqual(self.photos(), 1)


class Reading(unittest.TestCase):
    """Over SSH as the deploy users, rotated files included, into memory; never the session log (OPS-15 D20)."""

    def test_the_session_log_is_never_a_source(self):
        for name, (_, directory, filename) in tl.SOURCES.items():
            self.assertNotIn("sessions", directory + filename, name)
        with mock.patch.dict(tl.SOURCES, {"sessions": ("front", "/var/log/nginx", "coffee-cv-front.sessions")}), \
                self.assertRaises(SystemExit):
            tl.read_dir(Path("/nonexistent"))

    def test_over_ssh_each_host_by_its_alias(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0, stdout="line\n", stderr="")
        got = tl.read_ssh({"front": "webproxy-deploy", "inference": "webappremote"}, run=run)
        self.assertEqual({c[-2] for c in calls}, {"webproxy-deploy", "webappremote"})
        self.assertEqual(got, {name: ["line"] for name in tl.SOURCES})
        for cmd in calls:
            self.assertNotIn("sessions", cmd[-1])
            self.assertIn("zcat -f", cmd[-1])

    def test_a_directory_with_rotated_and_compressed_files_and_a_session_log_beside_them(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        a, b = rid(), rid()
        (root / "requests.jsonl").write_text(service(a) + "\n")
        (root / "requests.jsonl.1").write_text(service(b) + "\n")
        (root / "requests.jsonl.2.gz").write_bytes(gzip.compress((service(rid()) + "\n").encode()))
        (root / "requests.jsonl.bak").write_text(service(rid()) + "\n")   # not a rotated file: not read
        (root / "coffee-cv-front.sessions").write_text("203.0.113.9 the visitor's IP\n")
        got = tl.read_dir(root)
        self.assertEqual(len(got["service"]), 3)
        self.assertNotIn("203.0.113.9", json.dumps(got))


class TheRecordedRig(unittest.TestCase):
    """tests/fixtures/ops3_rig/: P4's browser check, as the front logged it (2026-11-09, version 1)."""

    def setUp(self):
        self.report = tl.build(tl.read_dir(RIG), DOMAIN, until="2026-11-09")

    def test_its_photos_and_timelines(self):
        by = {p.request_id: p for p in self.report.photos}
        self.assertEqual(len(by), 6)
        counted = sorted((p.control, p.outcome, bool(p.timeline.get("rerun_of"))) for p in by.values() if p.timeline)
        self.assertEqual(counted, [("choose_photo", "answered", False), ("choose_photo", "answered", False),
                                   ("choose_photo", "answered", True), ("example", "answered", False)])
        self.assertEqual(sum(p.timeline is None for p in by.values()), 2)   # another page's photo, the abandoned one
        self.assertEqual(sorted(e["outcome"] for e in self.report.flagged["unverifiable"]),
                         ["abandoned", "refused_on_page"])
        self.assertEqual(self.report.days["2026-11-09"]["by_example"], {"brazil-grinder": 1})
        self.assertEqual(self.report.days["2026-11-09"]["by_format"], {"jpeg": 5, "jxl": 1})

    def test_its_busy_retry(self):
        busy = next(p for p in self.report.photos if p.timeline and len(p.timeline["attempts"]) > 1)
        self.assertEqual([a["status"] for a in busy.timeline["attempts"]], [503, 503, 200])
        self.assertEqual(next(r for r in self.report.steps if r["step"] == "6")["all"]["median"], 9000)

    def test_the_command_line_from_a_directory(self):
        out = StringIO()
        with redirect_stdout(out):
            tl.main(["summary", "--from-dir", str(RIG), "--domain", DOMAIN])
        # Headless Chromium's page loads are a crawler's.
        self.assertIn("2026-11-09  loads 0 (+3 crawlers)  photos 6  timelines 4", out.getvalue())
        self.assertIn("unverifiable", out.getvalue())


class TheRigSinceML37(unittest.TestCase):
    """tests/fixtures/ops3_rig/'s lines of 2026-11-26 (ML-37 D27): the front's, the host's and the page's for three
    photos at version 2, written by hand to the lines' formats since ML-37 (D25, D27), not recorded: an answer, an
    answer with no preview (D23) and the host busy after the preview (D26)."""

    A, B, C = "4f0c2a7e9b1d43a8a6e2c5d7f8b90a11", "7d3e1b5a2c9f4e60b8a1d2c3e4f50b22", "a2b4c6d8e0f1435799aabbccddee0c33"

    def setUp(self):
        self.report = tl.build(tl.read_dir(RIG), DOMAIN, since="2026-11-26")
        self.by = {p.request_id: p for p in self.report.photos}

    def test_its_photos_read_at_version_2(self):
        self.assertEqual(set(self.by), {self.A, self.B, self.C})
        self.assertEqual({k: (p.timeline["v"], p.outcome) for k, p in self.by.items()},
                         {self.A: (2, "answered"), self.B: (2, "answered"), self.C: (2, "busy")})
        self.assertEqual(self.report.failures["front"], {"preview_not_made": 1, "busy": 1})
        self.assertEqual(self.report.failures["page"], {"busy": 1})

    def test_the_answers_steps(self):
        s = {key: measure(self.by[self.A]) for key, _, measure in tl.STEPS}
        self.assertEqual((s["8p"], s["12s"], s["14"], s["14s"]), (690, 35, 12, 8))
        self.assertEqual((s["12"], s["13a"], s["13b"]), (None, None, None))   # version 1's host preview: none
        self.assertEqual(s["16"], 15850 - 12900)   # the classification, from the host's first line on the page

    def test_the_photo_with_no_preview_has_no_preview_steps(self):
        s = {key: measure(self.by[self.B]) for key, _, measure in tl.STEPS}
        self.assertEqual((s["8p"], s["13p"], s["14"]), (None, None, None))
        self.assertEqual(tl.as_json(self.report)["photos"][[p.request_id for p in self.report.photos].index(self.B)]
                         ["preview_error"], "MemoryError: ")


if __name__ == "__main__":
    unittest.main()
