"""The front's queue (ticket OPS-8 P2; ADR 0044; GLOSSARY.md "Queue", "photos ahead"). Plain unittest.

    python -m unittest tests.test_front_queue

webapp/front/photo_queue.py holds the queue on its own, tested here with a fake clock: the places (D1, D6), the
canonicalizer's one-at-a-time gate (D7, D13), the turn to cross in arrival order with the photo being answered holding
no place, the photos ahead (D8), the estimate (OPS-30 D9: a turn fitted on the canonical photo's size, the canonicalizer
counted), what GET /queue says (D16) and the stop on SIGTERM (D18). Since OPS-30 the answer opens at admission: its
progress lines from then, through the wait for the canonicalizer and the canonicalization, and the preview after the
lines before it (D3, D7, D8; R2).
"""
from __future__ import annotations

import contextlib
import copy
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "webapp" / "front"))
import check_service  # noqa: E402
from photo_queue import CANONICALIZER_GATE, CLOSED, CROSSING_GATE, LEFT, TURN, Queue  # noqa: E402

from tests.test_front_check_service import (BOUNDARY, JPEG, SEGMENTATION, FakeInferenceHost, form, lines,  # noqa: E402
                                            forwarded_photo, free_port, full_queue, log_line)
from tests._tiers import real_data  # noqa: E402
from webapp import serving  # noqa: E402

MB = 1_000_000


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def a_queue(places: int = 3, **kw) -> tuple[Queue, FakeClock]:
    clock = FakeClock()
    return Queue(places=places, window=kw.pop("window", 20), retry_s=kw.pop("retry_s", (3, 30)), clock=clock, **kw), \
        clock


def there(view) -> bool:
    return True


def to_cross(q: Queue, ticket, canonical_bytes: int = MB, canonicalize_s: float = 5.0) -> None:
    """A ticket through the canonicalizer and to its turn, without waiting: the caller made sure it is next."""
    assert q.wait_for(ticket, CANONICALIZER_GATE, there, 0.01) == TURN
    q.canonicalized(ticket, canonical_bytes, canonicalize_s)
    q.release_canonicalizer(ticket)
    assert q.wait_for(ticket, CROSSING_GATE, there, 0.01) == TURN


def answer(q: Queue, canonical_bytes: int, turn_s: float) -> None:
    """A photo admitted alone and answered, its turn (crossing plus the host's answer) `turn_s` seconds."""
    ticket = q.admit()
    to_cross(q, ticket, canonical_bytes)
    q.crossed(ticket)
    q.answered(ticket, 1.0, turn_s - 1.0)


class Places(unittest.TestCase):
    """A photo takes a place at admission (D6); a full queue refuses the next; the photo being answered holds none."""

    def test_a_full_queue_admits_no_more(self):
        q, _ = a_queue(places=2)
        self.assertIsNotNone(q.admit())
        self.assertIsNotNone(q.admit())
        self.assertIsNone(q.admit())
        self.assertEqual(q.status()["free"], 0)

    def test_the_photo_being_answered_holds_no_place(self):
        q, _ = a_queue(places=1)
        first = q.admit()
        to_cross(q, first)
        self.assertEqual(q.status()["free"], 1)
        self.assertIsNotNone(q.admit())

    def test_a_visitor_who_leaves_frees_their_place(self):
        q, _ = a_queue(places=1)
        ticket = q.admit()
        q.leave(ticket)
        self.assertIsNotNone(q.admit())

    def test_a_closed_queue_admits_no_one(self):   # D18: stop admitting
        q, _ = a_queue()
        q.close()
        self.assertIsNone(q.admit())


class PhotosAhead(unittest.TestCase):
    """D8: the photos answered before this one, counting the one being answered now; never 0 while queued."""

    def test_in_arrival_order_counting_the_one_being_answered(self):
        q, _ = a_queue()
        first, second, third = q.admit(), q.admit(), q.admit()
        self.assertEqual([q.view(t)["ahead"] for t in (first, second, third)], [0, 1, 2])
        to_cross(q, first)
        self.assertEqual([q.view(t)["ahead"] for t in (second, third)], [1, 2])
        self.assertEqual(q.view(first)["stage"], "crossing")
        self.assertEqual(q.view(second)["stage"], "waiting_to_canonicalize")

    def test_those_behind_one_who_leaves_move_up(self):
        q, _ = a_queue()
        first, second, third = q.admit(), q.admit(), q.admit()
        to_cross(q, first)
        q.leave(second)
        self.assertEqual(q.view(third)["ahead"], 1)

    def test_a_new_visitor_is_told_every_photo_in_the_queue_and_the_one_answered(self):
        q, _ = a_queue()
        first = q.admit()
        q.admit()
        to_cross(q, first)
        self.assertEqual(q.status()["ahead"], 2)


class TheEstimate(unittest.TestCase):
    """OPS-30 D9, D12, D13: eta_s is the time left on the photo being answered plus each photo ahead's turn and the
    visitor's own; a photo not yet canonicalized is answered no earlier than its own canonicalization ends (each one
    ahead of it at the canonicalizer and its own, at the median canonicalization time) plus its own turn. A turn is a
    fixed part plus a part per MB of canonical photo (a typical 1.3 MB while it is not made), fitted on the window of
    answered photos' crossing plus host time, seeded at 6.7 s + 4.1 s/MB while fewer than 5 are answered or their sizes
    span under 1 MB; the canonicalization's median seeded at 5 s. Whole seconds, at least 1. Values worked by hand from
    those numbers."""

    def test_a_visitor_with_nothing_ahead_is_told_its_canonicalization_and_one_seeded_turn(self):
        q, _ = a_queue()
        self.assertEqual(q.status()["eta_s"], 18)   # 5 + 6.7 + 4.1 * 1.3 = 17.03

    def test_a_photo_waiting_for_the_canonicalizer_behind_others(self):
        q, clock = a_queue()
        slow = q.admit()
        to_cross(q, slow, canonicalize_s=20.0)   # the window's one canonicalization: the median is 20 s
        q.answered(slow, None, None)
        first, second, third = q.admit(), q.admit(), q.admit()
        assert q.wait_for(first, CANONICALIZER_GATE, there, 0.01) == TURN
        # Its canonicalization ends after the two ahead of it and its own, 60 s, then a typical turn, 12.03 s; the
        # classifier alone would answer it after three typical turns, 36.09 s.
        self.assertEqual(q.view(third)["eta_s"], 73)
        self.assertEqual(q.view(second)["eta_s"], 53)   # 40 + 12.03
        clock.now += 5   # the photo being canonicalized has 15 s left
        self.assertEqual(q.view(third)["eta_s"], 68)
        self.assertEqual(q.view(first)["eta_s"], 28)   # 15 + 12.03
        self.assertEqual(q.status()["eta_s"], 88)   # a photo sent now: 15 + 3 * 20 + 12.03

    def test_the_seeds_are_kept_until_five_photos_answered_then_the_fit_takes_over(self):   # D13
        q, _ = a_queue()
        for mb in (0.5, 1.0, 1.5, 2.0):   # turns of 2 s + 1 s/MB
            answer(q, int(mb * MB), 2 + mb)
        self.assertEqual(q.status()["eta_s"], 18)   # the seeds: 5 + 12.03
        answer(q, int(2.5 * MB), 4.5)
        self.assertEqual(q.status()["eta_s"], 9)   # 5 + 2 + 1.3

    def test_the_seeds_are_kept_while_the_sizes_span_under_a_megabyte(self):   # D13
        q, _ = a_queue()
        for mb in (0.5, 0.7, 0.9, 1.1, 1.4):
            answer(q, int(mb * MB), 2 + mb)
        self.assertEqual(q.status()["eta_s"], 18)
        answer(q, int(1.5 * MB), 3.5)
        self.assertEqual(q.status()["eta_s"], 9)

    def test_large_photos_ahead_are_counted_at_their_size(self):   # R5: the burst OPS-8 underestimated
        q, clock = a_queue()
        first, second, third = q.admit(), q.admit(), q.admit()
        to_cross(q, first, 3 * MB)   # a turn of 6.7 + 12.3 = 19 s
        for ticket, size in ((second, 4 * MB), (third, MB)):
            assert q.wait_for(ticket, CANONICALIZER_GATE, there, 0.01) == TURN
            q.canonicalized(ticket, size, 5.0)
            q.release_canonicalizer(ticket)
        clock.now += 5
        self.assertEqual(q.view(first)["eta_s"], 14)
        self.assertEqual(q.view(second)["eta_s"], 38)   # 14 + 6.7 + 16.4
        self.assertEqual(q.view(third)["eta_s"], 48)   # 37.1 + 6.7 + 4.1 = 47.9
        clock.now += 60   # the photo answered is overdue: nothing left on it, never less than a second
        self.assertEqual(q.view(first)["eta_s"], 1)

    def test_a_faster_link_is_learned_as_the_window_moves_on(self):
        q, _ = a_queue(window=5)
        for mb in (0.5, 1.0, 1.5, 2.0, 2.5):
            answer(q, int(mb * MB), 2 + mb)
        for mb in (0.5, 1.0, 1.5, 2.0, 2.5):   # the link twice as fast: the window holds these alone
            answer(q, int(mb * MB), 2 + mb / 2)
        self.assertEqual(q.status()["eta_s"], 8)   # 5 + 2 + 0.65

    def test_a_turn_cut_short_teaches_nothing(self):
        q, _ = a_queue()
        for mb in (0.5, 1.0, 1.5, 2.0):
            answer(q, int(mb * MB), 2 + mb)
        ticket = q.admit()
        to_cross(q, ticket, 3 * MB)
        q.answered(ticket, 1.0, None)
        self.assertEqual(q.status()["eta_s"], 18)   # still four answered: the seeds


class RetryAfter(unittest.TestCase):
    """D12, D16: when to ask again: at once (the lower bound) while a place is free, else the time left on the photo
    being answered plus one turn, kept between serving.toml's bounds."""

    def test_the_lower_bound_while_a_place_is_free(self):
        q, _ = a_queue(places=1)
        self.assertEqual(q.status()["retry_s"], 3)

    def test_a_full_queue_says_the_time_left_and_one_turn(self):
        q, clock = a_queue(places=1)
        first = q.admit()
        to_cross(q, first, 730_000)   # a seeded turn of 6.7 + 2.99 = 9.69 s
        q.admit()
        clock.now += 5
        self.assertEqual(q.status()["retry_s"], 17)   # 4.69 + a typical 12.03
        clock.now += 60
        self.assertEqual(q.status()["retry_s"], 13)

    def test_kept_below_the_upper_bound(self):
        q, _ = a_queue(places=1, retry_s=(3, 10))
        q.admit()
        self.assertEqual(q.status()["retry_s"], 10)


class Waiting(unittest.TestCase):
    """wait_for blocks a request's thread until its turn, in arrival order, calling its tick on every change and every
    `every` seconds; a tick that finds the visitor gone takes them out (D2, D11)."""

    def run_waiter(self, q: Queue, ticket, gate: str, tick=there, every: float = 0.02) -> list:
        got: list = []
        thread = threading.Thread(target=lambda: got.append(q.wait_for(ticket, gate, tick, every)), daemon=True)
        got.append(thread)
        thread.start()
        self.addCleanup(thread.join, 5)
        return got

    def test_the_canonicalizer_goes_in_arrival_order(self):
        q, _ = a_queue()
        first, second, third = q.admit(), q.admit(), q.admit()
        order: list[str] = []
        lock = threading.Lock()

        def through(name, ticket):
            self.assertEqual(q.wait_for(ticket, CANONICALIZER_GATE, there, 0.02), TURN)
            with lock:
                order.append(name)
            time.sleep(0.05)
            q.canonicalized(ticket, MB, 5.0)
            q.release_canonicalizer(ticket)

        threads = [threading.Thread(target=through, args=(n, t)) for n, t in (("third", third), ("second", second))]
        for thread in threads:
            thread.start()
        time.sleep(0.1)
        self.assertEqual(order, [], "a later photo took the canonicalizer before the first")
        through("first", first)
        for thread in threads:
            thread.join(5)
        self.assertEqual(order, ["first", "second", "third"])

    def test_a_photo_with_nothing_ahead_crosses_while_its_preview_is_made(self):   # D13
        q, _ = a_queue()
        first, second = q.admit(), q.admit()
        self.assertEqual(q.wait_for(first, CANONICALIZER_GATE, there, 0.02), TURN)
        q.canonicalized(first, MB, 5.0)
        self.assertEqual(q.wait_for(first, CROSSING_GATE, there, 0.02), TURN)   # the canonicalizer still held
        waiter = self.run_waiter(q, second, CANONICALIZER_GATE)
        time.sleep(0.1)
        self.assertEqual(waiter[1:], [], "the next photo was canonicalized beside a preview")
        q.release_canonicalizer(first)
        waiter[0].join(5)
        self.assertEqual(waiter[1:], [TURN])

    def test_the_next_photo_crosses_when_the_one_answered_is_done(self):
        q, _ = a_queue()
        first, second = q.admit(), q.admit()
        to_cross(q, first)
        self.assertEqual(q.wait_for(second, CANONICALIZER_GATE, there, 0.02), TURN)
        q.canonicalized(second, MB, 5.0)
        q.release_canonicalizer(second)
        waiter = self.run_waiter(q, second, CROSSING_GATE)
        time.sleep(0.1)
        self.assertEqual(waiter[1:], [])
        q.answered(first, 1.0, 10.0)
        waiter[0].join(5)
        self.assertEqual(waiter[1:], [TURN])

    def test_the_tick_sees_each_change_and_a_tick_that_finds_the_visitor_gone_takes_them_out(self):
        q, _ = a_queue()
        first, second, third = q.admit(), q.admit(), q.admit()
        to_cross(q, first)
        for ticket in (second, third):
            assert q.wait_for(ticket, CANONICALIZER_GATE, there, 0.01) == TURN
            q.canonicalized(ticket, MB, 5.0)
            q.release_canonicalizer(ticket)
        seen: list[int] = []
        gone = threading.Event()

        def tick(view):
            seen.append(view["ahead"])
            return not gone.is_set()

        waiter = self.run_waiter(q, third, CROSSING_GATE, tick, every=10)   # only changes wake it
        time.sleep(0.05)
        q.leave(second)
        time.sleep(0.05)
        gone.set()
        q.admit()   # a change that is not its turn
        waiter[0].join(5)
        self.assertEqual(waiter[1:], [LEFT])
        self.assertEqual(seen, [2, 1, 1])
        self.assertEqual(q.status()["free"], 2)

    def test_a_silent_wait_still_ticks_every_period(self):   # D11: the end-of-file check about once a second
        q, _ = a_queue()
        first, second = q.admit(), q.admit()
        self.assertEqual(q.wait_for(first, CANONICALIZER_GATE, there, 0.01), TURN)   # held: nothing changes
        ticks: list[float] = []
        waiter = self.run_waiter(q, second, CANONICALIZER_GATE, lambda view: ticks.append(time.monotonic()) or True,
                                 every=0.05)
        time.sleep(0.3)
        self.assertGreaterEqual(len(ticks), 4)
        q.release_canonicalizer(first)
        waiter[0].join(5)
        self.assertEqual(waiter[1:], [TURN])

    def test_a_stop_ends_every_wait(self):   # D18
        q, _ = a_queue()
        first, second = q.admit(), q.admit()
        self.assertEqual(q.wait_for(first, CANONICALIZER_GATE, there, 0.01), TURN)
        waiter = self.run_waiter(q, second, CANONICALIZER_GATE, every=10)
        time.sleep(0.05)
        q.close()
        waiter[0].join(5)
        self.assertEqual(waiter[1:], [CLOSED])

    def test_the_stop_drains_every_request_but_the_one_answered(self):   # D18: the photo answered is cut, as today
        q, _ = a_queue()
        first, second = q.admit(), q.admit()
        to_cross(q, first)
        q.close()
        threading.Timer(0.1, q.done, args=(second,)).start()
        t0 = time.monotonic()
        self.assertTrue(q.drain(5))
        self.assertGreater(time.monotonic() - t0, 0.05)
        third = Queue(places=1, window=20, retry_s=(3, 30))
        third.admit()
        third.close()
        self.assertFalse(third.drain(0.05))


# The check service's queue settings for these tests: serving.toml's, with the heartbeat and the end-of-file check
# shortened so that a test waits fractions of a second (serving.toml holds whole seconds; the service takes any).
HEARTBEAT_S, EOF_CHECK_S = 0.3, 0.05


def queue_config(**queue) -> dict:
    config = copy.deepcopy(serving.load())
    config["queue"].update({"heartbeat_s": HEARTBEAT_S, "eof_check_s": EOF_CHECK_S, **queue})
    return config


def progress(got: list[dict]) -> list[dict]:
    return [ln for ln in got if ln["part"] == "progress"]


def changes(lines: list[dict]) -> list[str]:
    """The stages progress lines told, each once where it began: the heartbeats between left out."""
    stages = [ln["stage"] for ln in lines]
    return [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]


class QueueRig(unittest.TestCase):
    """The check service in this process with a queue of `PLACES` places, its spool in a scratch directory, and the
    fake inference host of tests/test_front_check_service.py, its answers' lines 50 ms apart. After every test the
    spool is empty: every file is removed when its request ends, whatever the outcome (D22)."""

    PLACES = 3

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="front-queue-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.log_dir, cls.spool = cls.tmp / "log", cls.tmp / "spool"
        cls.log_dir.mkdir()
        cls.spool.mkdir()
        cls.inference = ThreadingHTTPServer(("127.0.0.1", 0), FakeInferenceHost)
        threading.Thread(target=cls.inference.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.inference.server_close)
        cls.addClassCleanup(cls.inference.shutdown)

    def setUp(self):
        FakeInferenceHost.seen.clear()
        FakeInferenceHost.reply = "stream"
        FakeInferenceHost.release.set()
        FakeInferenceHost.echo_id = True
        FakeInferenceHost.gap_s = 0.05
        self.addCleanup(setattr, FakeInferenceHost, "gap_s", 1.0)   # the other modules' tests time its gap
        self.addCleanup(FakeInferenceHost.release.set)
        self.service = self.serve()
        self.addCleanup(self.assert_spool_empty)

    def serve(self, **queue):
        server = check_service.make_server(("127.0.0.1", 0), f"http://127.0.0.1:{self.inference.server_address[1]}",
                                           self.log_dir, queue_config(places=self.PLACES, **queue), self.spool)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def assert_spool_empty(self):
        for _ in range(100):   # a request's files go once its answer has ended
            if not any(self.spool.iterdir()):
                return
            time.sleep(0.05)
        self.fail(f"left in the spool: {sorted(p.name for p in self.spool.iterdir())}")

    def post(self, body: bytes, server=None, name: str | None = None):
        """Opens the request; returns (connection, response), the caller reads it."""
        conn = http.client.HTTPConnection("127.0.0.1", (server or self.service).server_address[1], timeout=30)
        conn.request("POST", "/analyze", body=body, headers={
            "Content-Type": f"multipart/form-data; boundary={BOUNDARY}", "X-Request-Id": uuid.uuid4().hex})
        self.addCleanup(conn.close)
        return conn, conn.getresponse()

    def crossing(self, n: int = 1) -> None:
        """Waits until the fake inference host has had `n` photos."""
        for _ in range(200):
            if len(FakeInferenceHost.seen) >= n:
                return
            time.sleep(0.02)
        self.fail(f"the inference host had {len(FakeInferenceHost.seen)} photos, not {n}")

    def line(self, resp) -> dict:
        return log_line(self.log_dir, resp.getheader("X-Request-Id"))

    def next_line(self, resp) -> dict:
        return json.loads(resp.readline())

    def preview(self, resp) -> list[dict]:
        """Reads the answer up to its preview, which goes out after the progress lines before it (OPS-30 D8): those
        lines, all progress lines. The photo has been canonicalized, and its canonical photo kept, by then."""
        before = []
        while (ln := self.next_line(resp))["part"] != "preview":
            self.assertEqual(ln["part"], "progress", f"{ln['part']} before the preview")
            before.append(ln)
        return before


class AQueuedPhoto(QueueRig):
    def test_a_second_photo_waits_and_is_told_the_photos_ahead_then_answered(self):   # D1, D8, D9, D14
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG))
        self.preview(first)
        self.crossing()
        _, second = self.post(form("second.jpg", JPEG))
        self.assertEqual(second.status, 200)
        self.preview(second)
        waiting, times = [], []
        for _ in range(4):
            waiting.append(self.next_line(second))
            times.append(time.monotonic())
        for ln in waiting:
            self.assertEqual((ln["part"], ln["stage"], ln["ahead"]), ("progress", "queued", 1))
            self.assertIsInstance(ln["eta_s"], int)
            self.assertGreaterEqual(ln["eta_s"], 1)
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertLess(max(gaps), HEARTBEAT_S + 0.25, "a waiter went silent for longer than the heartbeat")
        self.assertEqual(len(FakeInferenceHost.seen), 1, "the second photo crossed beside the first")
        FakeInferenceHost.release.set()
        rest = [json.loads(ln) for ln in second.read().splitlines()]
        stages = [ln["stage"] for ln in progress(rest)]
        self.assertIn([s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]],
                      (["queued", "crossing", "classifying"], ["crossing", "classifying"]))
        self.assertNotIn("ahead", {k for ln in progress(rest) if ln["stage"] != "queued" for k in ln})
        self.assertEqual([ln["part"] for ln in rest if ln["part"] != "progress"], ["segmentation", "classification"])
        self.assertEqual(rest[-2:], [json.loads(SEGMENTATION), {"part": "classification"}],
                         "a progress line after the host's first line")
        self.assertEqual([forwarded_photo(s["body"])[0] for s in FakeInferenceHost.seen],
                         ["first.jxl", "second.jxl"])
        first.read()

    def test_a_photo_with_nothing_ahead_is_told_its_canonicalization_then_its_turn(self):   # D9; OPS-30 D7, D8
        _, resp = self.post(form("beans.jpg", JPEG))
        got = [json.loads(ln) for ln in resp.read().splitlines()]
        self.assertEqual((got[0]["part"], got[0]["stage"]), ("progress", "canonicalizing"))
        self.assertEqual([ln["part"] for ln in got if ln["part"] != "progress"],
                         ["preview", "segmentation", "classification"])
        self.assertEqual(changes(progress(got)), ["canonicalizing", "crossing", "classifying"])
        self.assertNotIn("ahead", {k for ln in progress(got) for k in ln})
        before = got[:[ln["part"] for ln in got].index("preview")]
        self.assertIn("canonicalizing", {ln["stage"] for ln in before}, "the preview came before its canonicalization")

    def test_the_preview_goes_out_when_made_after_the_lines_before_it(self):   # D9; OPS-30 D8
        """A preview made after the photo crossed goes out then, after the lines that told the crossing, and the host's
        lines still after it; a photo's turn is still told from crossing, never from classifying."""
        real = check_service.preview.from_canonical

        def slow(canon):
            self.crossing()   # the photo has crossed before its preview is made
            time.sleep(0.2)
            return real(canon)

        with mock.patch.object(check_service.preview, "from_canonical", new=slow):
            _, resp = self.post(form("beans.jpg", JPEG))
            got = [json.loads(ln) for ln in resp.read().splitlines()]
        parts = [ln["part"] for ln in got]
        self.assertEqual(changes(progress(got[:parts.index("preview")])), ["canonicalizing", "crossing", "classifying"])
        self.assertEqual([p for p in parts if p != "progress"], ["preview", "segmentation", "classification"])

    def test_the_log_line_of_a_queued_photo(self):   # D19
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG))
        self.preview(first)
        self.crossing()
        _, second = self.post(form("second.jpg", JPEG))
        self.preview(second)
        time.sleep(0.3)
        FakeInferenceHost.release.set()
        first.read()
        second.read()
        line = self.line(second)
        self.assertEqual((line["outcome"], line["queue_places_free"], line["ahead_at_entry"]), ("relayed", 3, 1))
        self.assertIsInstance(line["eta_s_at_entry"], int)
        self.assertGreaterEqual(line["queue_wait_ms"], 250)
        self.assertIsInstance(line["canonicalize_wait_ms"], int)
        self.assertNotIn("left_stage", line)


@contextlib.contextmanager
def held_canonicalization(*names: str, seconds: float = 10):
    """The canonicalization of each photo in `names` held until the block's `release` is set, or for `seconds`: a
    photo being canonicalized, and the photos behind it waiting for the canonicalizer (OPS-30 R2). Yields (held,
    release): `held` is set once one of them is being canonicalized."""
    held, release = threading.Event(), threading.Event()
    real = check_service.canonical.canonicalize_with

    def slow(data, filename, *args):
        if filename in names:
            held.set()
            release.wait(seconds)
        return real(data, filename, *args)

    with mock.patch.object(check_service.canonical, "canonicalize_with", side_effect=slow):
        try:
            yield held, release
        finally:
            release.set()


def timed_lines(resp, until) -> list[tuple[float, dict]]:
    """The answer's lines with when each arrived, read until `until(line)` is true, that line included."""
    got = []
    while True:
        ln = json.loads(resp.readline())
        got.append((time.monotonic(), ln))
        if until(ln):
            return got


class FromAdmission(QueueRig):
    """OPS-30 D3, D5, D7, D8: the answer opens when the photo is admitted, and its progress lines go out from then,
    through the wait for the canonicalizer and the canonicalization, so no admitted photo is silent for longer than the
    heartbeat (R2)."""

    def test_the_estimate_learns_each_canonicalizations_time(self):   # D9, D12
        with held_canonicalization("beans.jpg", seconds=2.0):
            _, resp = self.post(form("beans.jpg", JPEG))
            lines(resp, progress=True)
        # A photo sent now: its canonicalization at the window's one, 2 s and the small photo's own, then a seeded
        # typical turn, 12.03 s; at the seed it would be 18.
        self.assertEqual(self.service.RequestHandlerClass.queue.status()["eta_s"], 15)

    def test_a_photo_waiting_for_the_canonicalizer_is_told_its_photos_ahead(self):   # D3, D7
        with held_canonicalization("first.jpg", seconds=1.5) as (held, _):
            _, first = self.post(form("first.jpg", JPEG))
            self.assertTrue(held.wait(10))
            t0 = time.monotonic()
            _, second = self.post(form("second.jpg", JPEG))
            self.assertEqual((second.status, second.getheader("Content-Type")), (200, "application/x-ndjson"))
            self.assertLess(time.monotonic() - t0, 1, "the answer waited for the canonicalizer before it opened")
            got = timed_lines(second, lambda ln: ln.get("stage") != "waiting_to_canonicalize")
        waiting = [ln for _, ln in got[:-1]]
        self.assertGreaterEqual(len(waiting), 3)
        for ln in waiting:
            self.assertEqual((ln["part"], ln["stage"], ln["ahead"]), ("progress", "waiting_to_canonicalize", 1))
            self.assertIsInstance(ln["eta_s"], int)
        gaps = [b - a for (a, _), (b, _) in zip(got, got[1:])]
        self.assertLess(max(gaps), HEARTBEAT_S + 0.25, "a photo waiting for the canonicalizer went silent")
        self.assertEqual(got[-1][1]["stage"], "canonicalizing")
        first.read()
        second.read()

    def test_a_slow_canonicalization_is_never_silent_for_longer_than_the_heartbeat(self):   # R2, D7
        with held_canonicalization("beans.jpg", seconds=1.5):
            t0 = time.monotonic()
            _, resp = self.post(form("beans.jpg", JPEG))
            self.assertEqual(resp.status, 200)
            got = timed_lines(resp, lambda ln: ln["part"] == "preview")
        self.assertLess(got[0][0] - t0, 0.5, "the first line waited for the canonicalization")
        canonicalizing = [ln for _, ln in got if ln.get("stage") == "canonicalizing"]
        self.assertGreaterEqual(len(canonicalizing), 4, "no heartbeat while the photo was canonicalized")
        self.assertEqual(got[0][1]["stage"], "canonicalizing", "nothing ahead: its first line is its canonicalization")
        for ln in canonicalizing:
            self.assertEqual(set(ln), {"part", "stage", "eta_s"})
        gaps = [b - a for (a, _), (b, _) in zip(got, got[1:])]
        self.assertLess(max(gaps), HEARTBEAT_S + 0.25, "a photo being canonicalized went silent")
        rest = lines(resp, progress=True)
        self.assertEqual([ln["part"] for ln in rest if ln["part"] != "progress"], ["segmentation", "classification"])

    def test_a_visitor_gone_while_their_photo_is_canonicalized_leaves_once_it_is_done(self):   # D2, D11
        with held_canonicalization("leaver.jpg", seconds=1.0) as (held, release):
            conn, resp = self.post(form("leaver.jpg", JPEG))
            self.assertTrue(held.wait(10))
            self.assertEqual(self.next_line(resp)["stage"], "canonicalizing")
            rid = resp.getheader("X-Request-Id")
            hang_up(conn, resp)
            time.sleep(3 * EOF_CHECK_S)   # its close seen while canonicalizing
            release.set()
            line = log_line(self.log_dir, rid)
        self.assertEqual((line["status"], line["outcome"], line["left_stage"]), (200, "left_queue", "canonicalizing"))
        self.assertNotIn("preview_build_ms", line, "a preview was made for no one")
        self.assertEqual(FakeInferenceHost.seen, [])
        self.assertEqual(self.service.RequestHandlerClass.queue.status()["free"], self.PLACES)

    def test_a_stop_tells_a_photo_waiting_for_the_canonicalizer_the_classifier_is_offline(self):   # OPS-8 D18
        with held_canonicalization("first.jpg", seconds=1.0) as (held, release):
            _, first = self.post(form("first.jpg", JPEG))
            self.assertTrue(held.wait(10))
            _, second = self.post(form("second.jpg", JPEG))
            self.assertEqual(self.next_line(second)["stage"], "waiting_to_canonicalize")
            self.service.RequestHandlerClass.queue.close()
            got = lines(second)
            release.set()
            first.read()
        self.assertEqual((second.status, got), (200, [{"part": "error", "outcome": "offline",
                                                       "message": check_service.MESSAGES["offline"]}]))
        self.assertEqual(self.line(second)["outcome"], "offline")


def hang_up(conn, resp) -> None:
    """The visitor closes the connection, as a browser does when its tab closes."""
    resp.close()
    conn.close()


class Arrivals(QueueRig):
    PLACES = 10

    def test_arrival_order_is_kept_and_a_full_queue_is_a_503_with_retry_after(self):   # D1, D6, D12
        FakeInferenceHost.release.clear()
        answers = []
        for i in range(11):   # one crossing, then ten waiting: every place taken
            _, resp = self.post(form(f"photo{i:02}.jpg", JPEG))
            self.preview(resp)   # through the canonicalizer, in order
            answers.append(resp)
        self.crossing()
        _, refused = self.post(form("photo11.jpg", JPEG))
        self.assertEqual((refused.status, json.loads(refused.read())),
                         (503, {"error": check_service.MESSAGES["busy"]}))
        retry = int(refused.getheader("Retry-After"))
        self.assertGreaterEqual(retry, 3)
        self.assertLessEqual(retry, 30)
        line = self.line(refused)
        self.assertEqual((line["status"], line["outcome"], line["queue_places_free"]), (503, "queue_full", 0))
        ahead = [self.next_line(resp) for resp in answers[1:]]
        self.assertEqual([ln["ahead"] for ln in ahead], list(range(1, 11)))
        FakeInferenceHost.release.set()
        for resp in answers:
            resp.read()
        self.assertEqual([forwarded_photo(s["body"])[0] for s in FakeInferenceHost.seen],
                         [f"photo{i:02}.jxl" for i in range(11)])

    def test_get_queue_says_the_places_free_the_photos_ahead_and_when_to_ask_again(self):   # D16
        def status():
            conn = http.client.HTTPConnection("127.0.0.1", self.service.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            conn.request("GET", "/queue")
            resp = conn.getresponse()
            return resp, json.loads(resp.read())

        resp, idle = status()
        self.assertEqual((resp.status, resp.getheader("Content-Type"), resp.getheader("Cache-Control")),
                         (200, "application/json", "no-store"))
        self.assertEqual(set(idle), {"free", "ahead", "eta_s", "retry_s"})
        self.assertEqual((idle["free"], idle["ahead"], idle["retry_s"]), (10, 0, 3))
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG))
        self.preview(first)
        self.crossing()
        _, second = self.post(form("second.jpg", JPEG))
        self.preview(second)
        _, busy = status()
        self.assertEqual((busy["free"], busy["ahead"]), (9, 2))
        self.assertGreater(busy["eta_s"], idle["eta_s"])
        with full_queue(self.service):   # the places left taken
            _, full = status()   # never waits on a gate
        self.assertEqual(full["free"], 0)
        self.assertGreater(full["retry_s"], 3)
        FakeInferenceHost.release.set()
        first.read()
        second.read()


class VisitorsWhoLeave(QueueRig):
    """D2, D11: a visitor who closes the connection is dropped, at each stage, and those behind move up; logged as
    left_queue with the stage."""

    def test_while_queued(self):
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG))
        self.preview(first)
        self.crossing()
        conn, leaver = self.post(form("leaver.jpg", JPEG))
        self.preview(leaver)
        _, third = self.post(form("third.jpg", JPEG))
        self.preview(third)
        self.assertEqual(self.next_line(third)["ahead"], 2)
        rid = leaver.getheader("X-Request-Id")
        hang_up(conn, leaver)
        t0 = time.monotonic()
        while (ln := self.next_line(third))["ahead"] == 2:
            pass
        self.assertEqual(ln["ahead"], 1)
        self.assertLess(time.monotonic() - t0, 1, "the visitor who left was not dropped within a second")
        line = log_line(self.log_dir, rid)
        self.assertEqual((line["outcome"], line["left_stage"]), ("left_queue", "queued"))
        FakeInferenceHost.release.set()
        first.read()
        third.read()
        self.assertEqual([forwarded_photo(s["body"])[0] for s in FakeInferenceHost.seen], ["first.jxl", "third.jxl"])

    def test_while_waiting_for_the_canonicalizer(self):   # D7: no stream yet, but the wait is checked
        held, release = threading.Event(), threading.Event()
        real = check_service.canonical.canonicalize_with

        def slow(data, filename, *args):
            if filename == "first.jpg":
                held.set()
                release.wait(10)
            return real(data, filename, *args)

        self.addCleanup(release.set)
        with mock.patch.object(check_service.canonical, "canonicalize_with", side_effect=slow):
            results = {}
            threading.Thread(target=lambda: results.update(first=self.post(form("first.jpg", JPEG))[1].read()),
                             daemon=True).start()
            self.assertTrue(held.wait(10))
            conn = http.client.HTTPConnection("127.0.0.1", self.service.server_address[1], timeout=30)
            rid = uuid.uuid4().hex
            conn.request("POST", "/analyze", body=form("leaver.jpg", JPEG), headers={
                "Content-Type": f"multipart/form-data; boundary={BOUNDARY}", "X-Request-Id": rid})
            time.sleep(0.2)   # admitted, waiting
            self.assertEqual(self.service.RequestHandlerClass.queue.status()["free"], 1)
            conn.close()
            line = log_line(self.log_dir, rid)
            release.set()
        self.assertEqual((line["outcome"], line["left_stage"]), ("left_queue", "waiting_to_canonicalize"))
        self.assertGreaterEqual(line["canonicalize_wait_ms"], 150)
        self.assertNotIn("canonicalize_ms", line)
        self.assertEqual(self.service.RequestHandlerClass.queue.status()["free"], 2)   # the first still has its own

    def test_while_crossing(self):   # the crossing is stopped (D11)
        stalled = socket.create_server(("127.0.0.1", 0))   # an inference host that takes the photo and never reads it
        self.addCleanup(stalled.close)
        held = []
        threading.Thread(target=lambda: held.append(stalled.accept()[0]), daemon=True).start()
        self.addCleanup(lambda: [s.close() for s in held])
        service = check_service.make_server(("127.0.0.1", 0), f"http://127.0.0.1:{stalled.getsockname()[1]}",
                                            self.log_dir, queue_config(places=self.PLACES), self.spool)
        threading.Thread(target=service.serve_forever, daemon=True).start()
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)
        with big_canonical_photos():
            conn, resp = self.post(form("beans.jpg", JPEG), server=service)
            self.preview(resp)
            self.assertEqual(self.next_line(resp)["stage"], "crossing")
            rid = resp.getheader("X-Request-Id")
            hang_up(conn, resp)
            line = log_line(self.log_dir, rid)
        self.assertEqual((line["outcome"], line["left_stage"]), ("left_queue", "crossing"))
        self.assertLess(line["total_ms"], 5000)
        self.assertEqual(service.RequestHandlerClass.queue.status(),
                         {**service.RequestHandlerClass.queue.status(), "free": self.PLACES, "ahead": 0})

    def test_while_classifying(self):   # D19: the page's Cancel once the photo has crossed, before the host's first line
        FakeInferenceHost.release.clear()
        conn, resp = self.post(form("beans.jpg", JPEG))
        self.preview(resp)
        while self.next_line(resp)["stage"] != "classifying":
            pass
        rid = resp.getheader("X-Request-Id")
        hang_up(conn, resp)
        time.sleep(3 * EOF_CHECK_S)   # the visitor's close seen while the host classifies
        _, behind = self.post(form("behind.jpg", JPEG))
        self.preview(behind)
        time.sleep(0.3)
        self.assertEqual(len(FakeInferenceHost.seen), 1, "the next photo crossed while the host was still classifying")
        FakeInferenceHost.release.set()
        line = log_line(self.log_dir, rid)
        self.assertEqual((line["status"], line["outcome"], line["left_stage"]), (200, "left_queue", "classifying"))
        self.assertEqual(line["relayed_bytes"], 0)
        behind.read()
        self.assertEqual(len(FakeInferenceHost.seen), 2)


@contextlib.contextmanager
def big_canonical_photos(size: int = 8 * MB):
    """Each upload's canonical photo `size` bytes, made at once, and its preview a few bytes: what the queue does with a
    large photo, without the seconds a real one takes to canonicalize."""
    made = types.SimpleNamespace(canonical=bytes(size), width=4000, height=3000, bits=8)
    # Plain functions, not mocks: a mock keeps every call's arguments, each upload's photo among them.
    with mock.patch.object(check_service.canonical, "canonicalize_with", new=lambda *args: made), \
            mock.patch.object(check_service.preview, "from_canonical", new=lambda canon: b"\xff\xd8 a preview"):
        yield


class TheSpool(QueueRig):
    """D22, R6: the upload and its canonical photo wait on disk; a spool that cannot be written is a 500, failed."""

    def test_a_spool_that_cannot_be_written_is_failed(self):
        service = check_service.make_server(("127.0.0.1", 0), f"http://127.0.0.1:{self.inference.server_address[1]}",
                                            self.log_dir, queue_config(), self.tmp / "no-such-directory")
        threading.Thread(target=service.serve_forever, daemon=True).start()
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)
        _, resp = self.post(form("beans.jpg", JPEG), server=service)
        self.assertEqual((resp.status, json.loads(resp.read())), (500, {"error": check_service.MESSAGES["failed"]}))
        line = self.line(resp)
        self.assertEqual(line["outcome"], "failed")
        self.assertTrue(line["error"].startswith("spool: FileNotFoundError"), line["error"])
        self.assertEqual(FakeInferenceHost.seen, [])

    def test_a_canonical_photo_that_cannot_be_kept_is_a_failed_error_line(self):   # OPS-30 D6: the answer is open
        with mock.patch.object(check_service.Spool, "keep", side_effect=check_service.SpoolFailed(OSError(28, "No space left on device"))):
            _, resp = self.post(form("beans.jpg", JPEG))
            got = lines(resp)
        self.assertEqual((resp.status, got), (200, [{"part": "error", "outcome": "failed",
                                                     "message": check_service.MESSAGES["failed"]}]))
        line = self.line(resp)
        self.assertEqual((line["status"], line["outcome"], line["error"]), (200, "failed", "spool: OSError: [Errno 28] No space left on device"))
        self.assertEqual(self.service.RequestHandlerClass.queue.status()["free"], self.PLACES)

    def test_the_waiting_photos_are_files_while_they_wait(self):
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG))
        self.preview(first)
        self.crossing()
        _, second = self.post(form("second.jpg", JPEG))
        self.preview(second)
        names = sorted(p.name.rsplit("-", 1)[0] for p in self.spool.iterdir())
        self.assertEqual(names, ["coffee-cv-canonical"] * 2 + ["coffee-cv-upload"] * 2)
        FakeInferenceHost.release.set()
        first.read()
        second.read()


def resident_mb() -> float:
    status = dict(ln.split(":", 1) for ln in Path("/proc/self/status").read_text().splitlines() if ":" in ln)
    return int(status["VmRSS"].split()[0]) / 1024


class Memory(QueueRig):
    PLACES = 10

    @unittest.skipUnless(Path("/proc/self/status").exists(), "reads /proc")
    def test_ten_waiting_7_mb_photos_do_not_grow_the_process(self):   # D22, R3
        upload = form("beans.jpg", JPEG + bytes(7 * MB))   # read into the spool, never whole into memory
        with big_canonical_photos(7 * MB):
            _, warm = self.post(upload)   # the allocator's first large blocks, before the measure
            warm.read()
            FakeInferenceHost.release.clear()
            _, first = self.post(upload)
            self.preview(first)
            self.crossing()
            before = resident_mb()
            waiting = []
            for _ in range(10):
                _, resp = self.post(upload)
                self.preview(resp)
                waiting.append(resp)
            grown = resident_mb() - before
            FakeInferenceHost.release.set()
            for resp in [first, *waiting]:
                resp.read()
        # Held in memory, the ten would be 140 MB (an upload and a canonical photo each).
        self.assertLess(grown, 35, f"the process grew {grown:.0f} MB with ten photos waiting")


@real_data   # a few seconds: a real check service process, started and stopped
class AStop(QueueRig):
    def test_on_sigterm_each_waiter_is_told_the_classifier_is_offline(self):   # D18
        port = free_port()
        env = {**os.environ, "TMPDIR": str(self.spool)}   # its spool (tempfile.gettempdir), as PrivateTmp's /tmp
        proc = subprocess.Popen([sys.executable, str(REPO / "webapp" / "front" / "check_service.py"), "--listen",
                                 f"127.0.0.1:{port}", "--inference",
                                 f"http://127.0.0.1:{self.inference.server_address[1]}", "--log-dir",
                                 str(self.log_dir)], env=env, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        self.addCleanup(proc.stderr.close)
        proc.stderr.readline()   # its start-up line: listening
        server = types.SimpleNamespace(server_address=("127.0.0.1", port))
        FakeInferenceHost.release.clear()
        _, first = self.post(form("first.jpg", JPEG), server=server)
        self.preview(first)
        self.crossing()
        waiters = []
        for name in ("second.jpg", "third.jpg"):
            _, resp = self.post(form(name, JPEG), server=server)
            self.preview(resp)
            self.assertEqual(self.next_line(resp)["stage"], "queued")
            waiters.append(resp)
        proc.send_signal(signal.SIGTERM)
        for resp in waiters:
            got = [json.loads(ln) for ln in resp.read().splitlines()]
            self.assertEqual(got[-1], {"part": "error", "outcome": "offline",
                                       "message": check_service.MESSAGES["offline"]})
            self.assertEqual(self.line(resp)["outcome"], "offline")
        self.assertEqual(proc.wait(10), 0)
        self.assertNotIn("classification", first.read().decode())   # the photo answered is cut, as before the queue
        FakeInferenceHost.release.set()
        # Only the cut photo's files are left, as on the front, where PrivateTmp empties /tmp at the next start.
        left = sorted(self.spool.iterdir())
        self.assertEqual([p.name.rsplit("-", 1)[0] for p in left], ["coffee-cv-canonical", "coffee-cv-upload"])
        for p in left:
            p.unlink()


if __name__ == "__main__":
    unittest.main()
