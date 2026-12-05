"""The front's queue (ticket OPS-8 P2; ADR 0044; GLOSSARY.md "Queue", "photos ahead"): the visitors' photos waiting at
the front for the classifier, answered one at a time in the order they arrived.

A photo takes one of the queue's places when it is admitted, after the check service's checks (D6), and keeps it until
it starts crossing to the inference host, its visitor leaves, or canonicalization refuses it; the photo being answered
holds none. Two one-at-a-time gates, each in arrival order, sit on its way: the canonicalizer, held from the
canonicalization through the preview's making (D7, D13), then the crossing, held until the inference host's answer has
ended. Python does not say which waiter gets a Lock next, so the order is a deque of tickets under one Condition (the
research note, analysis/ops8/research_request_queue.md).

The queue never sleeps, writes or reads a socket: a waiter's request thread calls wait_for with a `tick` that checks
its own connection and sends its own progress lines, and the queue only says whose turn it is, how many photos are
ahead (D8) and about when the answer comes (OPS-30 D9). The estimate counts both gates: a turn at the crossing is a
fixed part plus a part per MB of canonical photo, fitted on the window of answered photos' crossing plus host time (a
photo not yet canonicalized at a typical size), and a photo not yet canonicalized is answered no earlier than its own
canonicalization ends, at the window's median canonicalization time; the check service tells it each one's. Stdlib
only, with its stage names from coffeecv/answer_parts.py (OPS-32), itself stdlib; the clock is a parameter, so the tests
use a fake one.
"""
from __future__ import annotations

import math
import statistics
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the release's root: coffeecv/, as check_service.py's
from coffeecv import answer_parts  # noqa: E402

# The estimate's seeds (OPS-30 D9, D12): measurements, not limits, so constants here and not in serving.toml (ADR 0045).
# A turn (its crossing plus the host's whole answer, crossing_ms + to_end_ms) is a fixed part and a part per MB of
# canonical photo, fitted on the front's log of 2026-12-04 (OPS-30 §2, residual 1.0 s); a canonical photo not yet made
# counts at a typical size (OPS-8 §2); a canonicalization at 5 s, between OPS-8's load test (3.2-4.8 s) and the owner's
# own photos (8-12 s).
MB = 1_000_000
SEED_TURN_FIXED_S = 6.7
SEED_TURN_S_PER_MB = 4.1
TYPICAL_CANONICAL_BYTES = 1_300_000
SEED_CANONICALIZE_S = 5.0
# The turn's seeds are kept while fewer photos than this have been answered in the window, or their canonical sizes
# span less than this (OPS-30 D13).
FIT_MIN_TURNS = 5
FIT_MIN_SPAN_MB = 1.0

# The two gates (wait_for's `gate`), and what wait_for says.
CANONICALIZER_GATE, CROSSING_GATE = "canonicalizer", "crossing"
TURN, LEFT, CLOSED = "turn", "left", "closed"
# A ticket's stages, in order: the progress line's words (D9; the first two since OPS-30 D7), the log's left_stage any.
# The answer-parts module's names (OPS-32), so the words are said once.
WAITING_TO_CANONICALIZE, CANONICALIZING, QUEUED, CROSSING, CLASSIFYING = (
    answer_parts.WAITING_TO_CANONICALIZE, answer_parts.CANONICALIZING, answer_parts.QUEUED, answer_parts.CROSSING,
    answer_parts.CLASSIFYING)
NOT_CANONICALIZED = (WAITING_TO_CANONICALIZE, CANONICALIZING)


class Ticket:
    """One admitted photo: its stage, its canonical photo's size once known, and when its canonicalization and its turn
    began."""

    __slots__ = ("stage", "canonical_bytes", "canonicalize_started", "turn_started", "done")

    def __init__(self):
        self.stage = WAITING_TO_CANONICALIZE
        self.canonical_bytes: int | None = None
        self.canonicalize_started: float | None = None
        self.turn_started: float | None = None
        self.done = False


class Queue:
    def __init__(self, places: int, window: int, retry_s: tuple[int, int], clock: Callable[[], float] = time.monotonic):
        self.places, self.retry_bounds, self.clock = places, retry_s, clock
        self.cond = threading.Condition()
        self.line: deque[Ticket] = deque()   # admitted, not yet crossing, in arrival order
        self.current: Ticket | None = None   # the photo being answered: crossing, then classifying
        self.canonicalizing: Ticket | None = None   # the canonicalizer's holder, until its preview is made
        self.tickets: set[Ticket] = set()   # every ticket not yet done(), for the stop's drain
        self.closing = False
        self.version = 0   # bumped on every change a waiter may be told of
        self.turns: deque[tuple[float, float]] = deque(maxlen=window)   # answered photos' (MB, turn's seconds)
        self.turn_fit = (SEED_TURN_FIXED_S, SEED_TURN_S_PER_MB)   # the turn's fixed part and part per MB
        self.canonicalize_s: deque[float] = deque(maxlen=window)

    # ------------------------------------------------------------------------------------------- changes

    def _changed(self) -> None:
        self.version += 1
        self.cond.notify_all()

    def admit(self) -> Ticket | None:
        """A place taken (D6), or None when every place is taken or the queue is stopping (D18)."""
        with self.cond:
            if self.closing or len(self.line) >= self.places:
                return None
            ticket = Ticket()
            self.line.append(ticket)
            self.tickets.add(ticket)
            self._changed()
            return ticket

    def wait_for(self, ticket: Ticket, gate: str, tick: Callable[[dict], bool], every: float) -> str:
        """Blocks until it is `ticket`'s turn at `gate`, then takes it: TURN. In between, every `every` seconds and on
        every change, calls tick(view) outside the lock; a tick that returns False means the visitor has left: the
        ticket leaves the queue, LEFT. CLOSED once the queue is stopping (D18), the ticket left in place for close's
        drain."""
        may_take, take = self._GATES[gate]
        while True:
            with self.cond:
                if self.closing:
                    return CLOSED
                if may_take(self, ticket):
                    take(self, ticket)
                    self._changed()
                    return TURN
                view, version = self._view(ticket), self.version
            if not tick(view):
                self.leave(ticket)
                return LEFT
            with self.cond:
                if self.version == version and not self.closing:
                    self.cond.wait(every)

    def _may_canonicalize(self, ticket: Ticket) -> bool:
        first = next((t for t in self.line if t.stage == WAITING_TO_CANONICALIZE), None)
        return self.canonicalizing is None and first is ticket

    def _start_canonicalizing(self, ticket: Ticket) -> None:
        self.canonicalizing, ticket.stage, ticket.canonicalize_started = ticket, CANONICALIZING, self.clock()

    def _may_cross(self, ticket: Ticket) -> bool:
        return self.current is None and bool(self.line) and self.line[0] is ticket and ticket.stage == QUEUED

    def _start_crossing(self, ticket: Ticket) -> None:
        self.line.popleft()   # its place freed (D6)
        self.current, ticket.stage, ticket.turn_started = ticket, CROSSING, self.clock()

    # Each gate: whether it is the ticket's turn, and taking it, both under the lock.
    _GATES = {CANONICALIZER_GATE: (_may_canonicalize, _start_canonicalizing),
              CROSSING_GATE: (_may_cross, _start_crossing)}

    def canonicalized(self, ticket: Ticket, canonical_bytes: int, canonicalize_s: float) -> None:
        """Its canonical photo made: it may cross once its turn comes, even while its preview is being made (D13). The
        canonicalization's time joins the estimate's median (OPS-30 D9, D12)."""
        with self.cond:
            ticket.stage, ticket.canonical_bytes = QUEUED, canonical_bytes
            self.canonicalize_s.append(canonicalize_s)
            self._changed()

    def release_canonicalizer(self, ticket: Ticket) -> None:
        """The preview made, or the canonicalization refused: the next photo's turn at the canonicalizer."""
        with self.cond:
            if self.canonicalizing is ticket:
                self.canonicalizing = None
                self._changed()

    def leave(self, ticket: Ticket) -> None:
        """Out of the queue, its place freed (a visitor who left, a refusal, a stop); those behind move up. A photo
        being answered stops being answered."""
        with self.cond:
            if ticket in self.line:
                self.line.remove(ticket)
            if self.current is ticket:
                self.current = None
            self._changed()

    def crossed(self, ticket: Ticket) -> None:
        """The photo has crossed: the host is classifying it (D9's stage)."""
        with self.cond:
            ticket.stage = CLASSIFYING
            self._changed()

    def answered(self, ticket: Ticket, crossing_s: float | None, host_s: float | None) -> None:
        """The photo being answered is done: the next photo's turn. A turn whose crossing and host's answer both
        completed joins the window and the turn is fitted again (OPS-30 D9); a cut one (None) teaches nothing."""
        with self.cond:
            if crossing_s is not None and host_s is not None and ticket.canonical_bytes:
                self.turns.append((ticket.canonical_bytes / MB, crossing_s + host_s))
                self.turn_fit = self._fit(self.turns)
        self.leave(ticket)

    @staticmethod
    def _fit(turns: deque[tuple[float, float]]) -> tuple[float, float]:
        """The turn's fixed part and part per MB, by least squares on the window; the seeds while the window is too
        small or its sizes too alike to fit (OPS-30 D13)."""
        sizes = [mb for mb, _ in turns]
        if len(turns) < FIT_MIN_TURNS or max(sizes) - min(sizes) < FIT_MIN_SPAN_MB:
            return SEED_TURN_FIXED_S, SEED_TURN_S_PER_MB
        slope, fixed = statistics.linear_regression(sizes, [s for _, s in turns])
        return fixed, slope

    def done(self, ticket: Ticket) -> None:
        """Its request has ended, whatever the outcome: out of the queue if it still was, and drained."""
        self.leave(ticket)
        with self.cond:
            ticket.done = True
            self.tickets.discard(ticket)
            self._changed()

    def close(self) -> None:
        """Stop admitting (D18); every waiter's wait_for returns CLOSED."""
        with self.cond:
            self.closing = True
            self._changed()

    def drain(self, timeout: float) -> bool:
        """After close: waits until every request but the photo being answered has ended (each waiter told, D18), at
        most `timeout` seconds; False if some had not."""
        with self.cond:
            return self.cond.wait_for(lambda: self.tickets <= {self.current}, timeout)

    # ------------------------------------------------------------------------------------------- views

    def view(self, ticket: Ticket) -> dict:
        with self.cond:
            return self._view(ticket)

    def _view(self, ticket: Ticket) -> dict:
        """The ticket's stage, its photos ahead (D8) and the estimate (OPS-30 D9)."""
        if ticket is self.current:
            return {"stage": ticket.stage, "ahead": 0, "eta_s": self._seconds(self._left_on_current())}
        before = list(self.line)[:self.line.index(ticket)] if ticket in self.line else []
        return {"stage": ticket.stage, "ahead": len(before) + (self.current is not None),
                "eta_s": self._seconds(self._eta_s(before, ticket))}

    def _eta_s(self, before: list[Ticket], ticket: Ticket | None) -> float:
        """OPS-30 D9: the time left on the photo being answered and each photo ahead's turn; for a photo not yet
        canonicalized (None: one sent now), no less than the time until its own canonicalization ends, each photo ahead
        of it at the canonicalizer and its own at the median canonicalization time, the one being canonicalized at the
        time left on it. Then its own turn."""
        ready = self._left_on_current() + sum(map(self._turn_s, before))
        if ticket is None or ticket.stage in NOT_CANONICALIZED:
            median = self._median(self.canonicalize_s, SEED_CANONICALIZE_S)
            ahead = [t for t in before if t.stage in NOT_CANONICALIZED]
            ready = max(ready, sum(self._canonicalization_left(t, median) for t in [*ahead, ticket]))
        return ready + self._turn_s(ticket)

    def _canonicalization_left(self, ticket: Ticket | None, median: float) -> float:
        if ticket is not None and ticket.stage == CANONICALIZING:
            return max(0.0, ticket.canonicalize_started + median - self.clock())
        return median

    def status(self) -> dict:
        """What GET /queue says (D16): the places free, the photos ahead of a photo sent now and the estimate for it,
        and when to ask again (D12): at the lower bound while a place is free, else when the photo being answered
        should be done plus one turn, kept between the bounds. The same retry_s is a full queue's Retry-After."""
        with self.cond:
            free = self.places - len(self.line)
            left = self._left_on_current()
            low, high = self.retry_bounds
            retry = low if free > 0 else min(high, max(low, math.ceil(left + self._turn_s(None))))
            return {"free": max(0, free), "ahead": len(self.line) + (self.current is not None),
                    "eta_s": self._seconds(self._eta_s(list(self.line), None)),
                    "retry_s": retry}

    def _turn_s(self, ticket: Ticket | None) -> float:
        """A photo's turn, its crossing and the host's answer (OPS-30 D9): the fitted fixed part and part per MB of its
        canonical photo, a typical one's while it is not made yet. Never less than nothing, whatever a noisy fit says."""
        size = ticket.canonical_bytes if ticket is not None and ticket.canonical_bytes is not None \
            else TYPICAL_CANONICAL_BYTES
        fixed, per_mb = self.turn_fit
        return max(0.0, fixed + per_mb * size / MB)

    def _left_on_current(self) -> float:
        if self.current is None:
            return 0.0
        return max(0.0, self.current.turn_started + self._turn_s(self.current) - self.clock())

    @staticmethod
    def _seconds(s: float) -> int:
        return max(1, math.ceil(s - 1e-9))

    @staticmethod
    def _median(samples: deque, seed: float) -> float:
        return statistics.median(samples) if samples else seed


__all__ = ["Queue", "Ticket", "CANONICALIZER_GATE", "CROSSING_GATE", "TURN", "LEFT", "CLOSED",
           "WAITING_TO_CANONICALIZE", "CANONICALIZING", "QUEUED", "CROSSING", "CLASSIFYING"]
