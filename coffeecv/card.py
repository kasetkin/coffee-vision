"""Bighome's GTX 770 behind the two training commands (ticket ML-46 D2, D10-D12; plan P3): the client of
coffeecv.card_helper, which runs the frozen network in the card's own environment.

`--device cuda` on seg_finetune or fit_frozen_head puts the frozen network on the card; everything else stays in the
command. Without it nothing here runs. The card is used or the run stops: there is no fallback to the CPU, and no
restart. A run stops, with a CardError, on a helper that will not start, dies or does not answer; on weights that are
not the command's; on an embedding that is not finite; and on a failed reference check.

**The reference check (D12).** One fixed input is embedded by the CPU when the card is opened, and by the card then and
before each time the run saves its state (an epoch, a chunk of views, a split). Below COSINE_BAR the run stops, so
what is saved was embedded by a card that still computed right after it. The card repeats itself to the bit (cuDNN's
benchmark mode off), so a check that passes but differs from the first is counted too.
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Iterable, Iterator

import numpy as np
import torch

from coffeecv.config import REPO_ROOT

DEVICES = ("cpu", "cuda")
COSINE_BAR = 0.9999998            # ML-46 D4, D11: what two CPUs differ by (docs/agents/experiments.md)
START_S, ANSWER_S = 180.0, 60.0   # the longest wait for the helper's first message, and for an answer
ENV_FILES = ("gpu_env/uv.lock", "gpu_env/toolchain-linux-64.txt")     # what the card's environment is built from
CODE = ("coffeecv/card.py", "coffeecv/card_helper.py", "coffeecv/backbones.py", *ENV_FILES)   # what an embedding depends on


class CardError(RuntimeError):
    """The card, or its helper, cannot be trusted or reached: the run stops."""


def helper_command(network: str) -> list[str]:
    return [str(REPO_ROOT / "gpu_env" / "run.sh"), "python", "-m", "coffeecv.card_helper", "--network", network]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class Card:
    """One frozen network on the card. `submit` queues an input and returns at once; its Future gives (embedding,
    seconds on the card). `on_cpu` is the same network in this process, for the reference."""

    def __init__(self, network: str, weights_sha256: str, reference_shape: tuple[int, ...],
                 on_cpu: Callable[[np.ndarray], np.ndarray], command: list[str] | None = None):
        self._proc = subprocess.Popen(command or helper_command(network), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, bufsize=0, cwd=REPO_ROOT,
                                      env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
        self._buffer = bytearray()
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="card")     # one message each way at a time
        try:
            self.about = self._read_header(START_S)
            if self.about.get("weights_sha256") != weights_sha256:
                raise CardError(f"the helper loaded other weights for {network}: {self.about.get('weights_sha256')}, "
                                f"this run's are {weights_sha256}")
            self._reference = np.random.default_rng(46).standard_normal(reference_shape, dtype=np.float32)
            self._expected = on_cpu(self._reference)
            self._first: np.ndarray | None = None
            self.checks = {"n": 0, "lowest_cosine": 1.0, "not_identical": 0}
            self.check("start")
        except BaseException:
            self.close()
            raise

    # ---- messages

    def _read(self, n: int | None, deadline: float) -> bytes:
        """`n` bytes, or a line when None."""
        fd = self._proc.stdout.fileno()
        while True:
            end = n if n is not None else self._buffer.find(b"\n") + 1
            if (n is not None and len(self._buffer) >= n) or (n is None and end):
                out = bytes(self._buffer[:end])
                del self._buffer[:end]
                return out
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise CardError("the card's helper does not answer")
            if not (got := os.read(fd, 1 << 20)):
                raise CardError(f"the card's helper ended (exit code {self._proc.wait()}); its error is above")
            self._buffer += got

    def _read_header(self, wait_s: float) -> dict:
        header = json.loads(self._read(None, time.monotonic() + wait_s))
        if "error" in header:
            raise CardError(f"the card's helper stopped: {header['error']}")
        return header

    def _send(self, header: dict, x: np.ndarray | None = None) -> None:
        try:
            for part in (json.dumps(header).encode() + b"\n", None if x is None else memoryview(x).cast("B")):
                while part is not None and len(part):
                    part = part[self._proc.stdin.write(part):]
        except BrokenPipeError:
            raise CardError(f"the card's helper ended (exit code {self._proc.wait()}); its error is above") from None

    def _embed(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        x = np.ascontiguousarray(x, dtype=np.float32)
        self._send({"shape": list(x.shape)}, x)
        header = self._read_header(ANSWER_S)
        n = 4 * int(np.prod(header["shape"]))
        out = np.frombuffer(bytearray(self._read(n, time.monotonic() + ANSWER_S)), np.float32).reshape(header["shape"])
        if not np.isfinite(out).all():
            raise CardError("the card returned an embedding that is not finite")
        return out, header["seconds"]

    def _status(self) -> dict:
        self._send({"status": True})
        return self._read_header(ANSWER_S)

    # ---- what a run uses

    def submit(self, x: np.ndarray) -> "Future[tuple[np.ndarray, float]]":
        return self._worker.submit(self._embed, x)

    def check(self, when: str) -> None:
        """The reference check: call it before saving what the card embedded."""
        out, _ = self.submit(self._reference).result()
        if self._first is None:
            self._first = out
        c, same = cosine(out, self._expected), bool(np.array_equal(out, self._first))
        self.checks["n"] += 1
        self.checks["lowest_cosine"] = min(self.checks["lowest_cosine"], c)
        self.checks["not_identical"] += not same
        status = self._worker.submit(self._status).result()
        self.checks["peak_mib"] = status["peak_mib"]
        print(f"card check, {when}: cosine to the CPU 1 - {1 - c:.1e}, {'the same bits as' if same else 'DIFFERS from'} "
              f"the first; {status['temperature']} C, peak {status['peak_mib']} MiB", flush=True)
        if not c >= COSINE_BAR:              # a NaN fails too
            raise CardError(f"the reference check failed ({when}): cosine {c!r} to the CPU's embedding, below "
                            f"{COSINE_BAR}; nothing since the last check is saved")

    def identity(self) -> dict:
        """What a run's numbers depend on, for its resume fingerprint: the device, its torch, its environment."""
        env = hashlib.sha256(b"".join((REPO_ROOT / f).read_bytes() for f in ENV_FILES)).hexdigest()
        return {**{k: v for k, v in self.about.items() if k != "weights_sha256"}, "environment_sha256": env}

    def record(self) -> dict:
        """identity and how its checks went, for the run's config or card."""
        return {**self.identity(), "reference_checks": dict(self.checks)}

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._proc.stdin.close()
        try:
            self._proc.wait(10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc.stdout.close()


def fingerprint(card: Card | None) -> str:
    """The device in a resume fingerprint, so a state saved on one is not resumed on the other (R3)."""
    return "cpu" if card is None else json.dumps(card.identity(), sort_keys=True)


class CardBackbone:
    """A FrozenBackbone whose embedding runs on the card: what fit_frozen_head reads of one, the rest the CPU's."""

    def __init__(self, bb, command: list[str] | None = None, side: int = 224):
        self._bb = bb
        widths: list[int] = []

        def on_cpu(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                f = bb.features(torch.from_numpy(x))
            widths.extend(f[r].shape[1] for r in bb.readouts)
            return np.concatenate([f[r].float().numpy() for r in bb.readouts], axis=1)

        self.card = Card(bb.name, bb.weights_sha256, (2, 3, side, side), on_cpu, command)
        ends = np.cumsum(widths)
        self._columns = {r: slice(int(e - w), int(e)) for r, w, e in zip(bb.readouts, widths, ends)}

    def __getattr__(self, name: str):
        return getattr(self._bb, name)

    def embedded(self, batches: Iterable[torch.Tensor], readout: str) -> Iterator[tuple[np.ndarray, float]]:
        """(features, seconds on the card) per batch, in order; the next batch is prepared while the card works."""
        pending: deque[Future] = deque()
        for x in batches:
            pending.append(self.card.submit(x.numpy()))
            if len(pending) > 1:
                yield self._result(pending.popleft(), readout)
        while pending:
            yield self._result(pending.popleft(), readout)

    def _result(self, future: Future, readout: str) -> tuple[np.ndarray, float]:
        out, seconds = future.result()
        return out[:, self._columns[readout]], seconds
