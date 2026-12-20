"""An upload as the live site's front takes it: its limits from webapp/serving.toml's [front] (ADR 0045), and its
canonical photo made as the check service makes it (webapp/front/check_service.py): canonical.canonicalize_with with
FRONT_SETTINGS under the pixel ceiling, a RAW photo's its own (ML-19 D38, D24). For the offline tools that must read a
photo as the front does: ML-44's scan (scripts/find_false_positives.py) and part 2's check (coffeecv.negative_intake).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import PurePath

from coffeecv import canonical


@dataclass(frozen=True)
class FrontLimits:
    max_upload_mb: int
    max_pixels: int
    raw_max_pixels: int

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 2**20

    def pixel_ceiling(self, name: str) -> int:
        """The ceiling the check service gives a photo of this name: a RAW extension's its own."""
        return self.raw_max_pixels if PurePath(name).suffix.lower() in canonical.RAW_EXTENSIONS else self.max_pixels


@cache
def limits() -> FrontLimits:
    from webapp import serving   # stdlib only (tomllib)
    front = serving.load()["front"]
    return FrontLimits(front["max_upload_mb"], front["max_pixels"], front["raw_max_pixels"])


def canonicalize(data: bytes, name: str, max_pixels: int | None = None) -> canonical.Made:
    """The front's canonical photo of an upload: canonicalize_with, FRONT_SETTINGS, the front's pixel ceiling for
    `name` unless `max_pixels` is given. Raises canonical.Unreadable (TooLarge included) where the front refuses."""
    ceiling = limits().pixel_ceiling(name) if max_pixels is None else max_pixels
    return canonical.canonicalize_with(data, name, canonical.FRONT_SETTINGS, ceiling)
