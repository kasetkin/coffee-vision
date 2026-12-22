"""coffeecv.card_helper with a tiny network in place of the real ones, and one fault at its `at`-th answer: the
process tests/test_card.py starts. `python -m tests._card_helper_stub MODE AT`."""
import os
import sys
import time

import torch

from coffeecv import card_helper

DIGEST = "d" * 64


def network(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([x.mean(dim=(1, 2, 3)), x[:, 0, 0, 0], x.amax(dim=(1, 2, 3))], dim=1)


def main() -> int:
    mode, at = sys.argv[1], int(sys.argv[2])
    calls = 0

    def run(x):
        nonlocal calls
        calls += 1
        out = network(x)
        if calls >= at:
            if mode == "die":
                os._exit(3)
            if mode == "raise":
                raise RuntimeError("out of memory")
            if mode == "hang":
                time.sleep(60)
            if mode == "nan":
                out[0, 0] = float("nan")
            if mode == "drift":
                out = out + torch.tensor([0.01, 0.0, 0.0])
        return out

    print("a library's print, which must not reach the messages")
    card_helper.build = lambda name: (torch.nn.Identity(), run, "e" * 64 if mode == "weights" else DIGEST)
    if mode == "no_card":
        torch.cuda.is_available = lambda: False
    return card_helper.main(["--network", "stub", "--device", "cuda" if mode == "no_card" else "cpu"])


if __name__ == "__main__":
    sys.exit(main())
