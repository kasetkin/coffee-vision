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
ahead (D8) and about when the answer comes (D10). Stdlib only; the clock is a parameter, so the tests use a fake one.
"""
from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable

# The estimate's seeds (D10, D23): medians of the front's log, 2026-11-09 to 2026-12-03, 368 real photos (the ticket's
# §2). Measurements, not limits, so constants here and not in serving.toml (ADR 0045). The crossing's link rate, a
# canonical photo's size, and a photo's turn (its crossing plus the host's whole answer, crossing_ms + to_end_ms).
SEED_LINK_BITS_S = 7.3e6
TYPICAL_CANONICAL_BYTES = 1_300_000
SEED_TURN_S = 13.6
# The host's part of a turn, so that a typical photo's seeded turn is the log's 13.6 s: about 12.2 s.
SEED_HOST_S = SEED_TURN_S - TYPICAL_CANONICAL_BYTES * 8 / SEED_LINK_BITS_S

# The two gates (wait_for's `gate`), and what wait_for says.
CANONICALIZER_GATE, CROSSING_GATE = "canonicalizer", "crossing"
TURN, LEFT, CLOSED = "turn", "left", "closed"
# A ticket's stages, in order: the progress line's words (D9; the first two since OPS-30 D7), the log's left_stage any.
WAITING_TO_CANONICALIZE, CANONICALIZING, QUEUED, CROSSING, CLASSIFYING = (
    "waiting_to_canonicalize", "canonicalizing", "queued", "crossing", "classifying")


class Ticket:
    """One admitted photo: its stage, its canonical photo's size once known, and when its turn began."""

    __slots__ = ("stage", "canonical_bytes", "turn_started", "done")

    def __init__(self):
        self.stage = WAITING_TO_CANONICALIZE
        self.canonical_bytes: int | None = None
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
        self.link_bits_s: deque[float] = deque(maxlen=window)
        self.host_s: deque[float] = deque(maxlen=window)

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
        self.canonicalizing, ticket.stage = ticket, CANONICALIZING

    def _may_cross(self, ticket: Ticket) -> bool:
        return self.current is None and bool(self.line) and self.line[0] is ticket and ticket.stage == QUEUED

    def _start_crossing(self, ticket: Ticket) -> None:
        self.line.popleft()   # its place freed (D6)
        self.current, ticket.stage, ticket.turn_started = ticket, CROSSING, self.clock()

    # Each gate: whether it is the ticket's turn, and taking it, both under the lock.
    _GATES = {CANONICALIZER_GATE: (_may_canonicalize, _start_canonicalizing),
              CROSSING_GATE: (_may_cross, _start_crossing)}

    def canonicalized(self, ticket: Ticket, canonical_bytes: int) -> None:
        """Its canonical photo made: it may cross once its turn comes, even while its preview is being made (D13)."""
        with self.cond:
            ticket.stage, ticket.canonical_bytes = QUEUED, canonical_bytes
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
        """The photo being answered is done: the next photo's turn. A crossing and a host's answer that completed
        join the medians (D10); a cut one (None) teaches nothing."""
        with self.cond:
            if crossing_s and ticket.canonical_bytes:
                self.link_bits_s.append(ticket.canonical_bytes * 8 / crossing_s)
            if host_s is not None:
                self.host_s.append(host_s)
        self.leave(ticket)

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
        """The ticket's stage, its photos ahead (D8) and the estimate (D10): the time left on the photo being answered,
        each photo ahead's turn and its own."""
        if ticket is self.current:
            return {"stage": ticket.stage, "ahead": 0, "eta_s": self._seconds(self._left_on_current())}
        before = list(self.line)[:self.line.index(ticket)] if ticket in self.line else []
        return {"stage": ticket.stage, "ahead": len(before) + (self.current is not None),
                "eta_s": self._seconds(self._left_on_current() + sum(map(self._turn_s, before))
                                       + self._turn_s(ticket))}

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
                    "eta_s": self._seconds(left + sum(map(self._turn_s, self.line)) + self._turn_s(None)),
                    "retry_s": retry}

    def _turn_s(self, ticket: Ticket | None) -> float:
        """A photo's turn: its canonical bytes (a typical photo's, while it is not made yet) over the link rate, then
        the host's time."""
        size = ticket.canonical_bytes if ticket is not None and ticket.canonical_bytes is not None \
            else TYPICAL_CANONICAL_BYTES
        return size * 8 / self._median(self.link_bits_s, SEED_LINK_BITS_S) + self._median(self.host_s, SEED_HOST_S)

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
