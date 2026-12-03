"""The upload's form in the check service's spool (ticket OPS-8 D21, D22; ADR 0044): the visitor's body written to disk
as it is read, the `photo` field found in it by searching, and the form forwarded with the canonical photo in that
field's place, read back from disk in chunks.

    spool = Spool(Path("/tmp"))                 # one request's files
    body = spool.upload(rfile, length)          # mapped for the checks
    part = photo_span(content_type, body)
    form = ForwardedForm(spool.body(), part, spool.keep("canonical", canon))
    for piece in form.pieces(): ...             # the forwarded body, form.length bytes
    spool.close()                               # every file removed, whatever the outcome

Nothing here holds a photo whole in memory once it is spooled: the upload is mapped while it is checked, then read back
by byte range (os.pread), so its pages are the page cache's, never the process's, however long it waits. Stdlib only.
"""
from __future__ import annotations

import mmap
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path, PurePath
from typing import NamedTuple
from urllib.parse import unquote

CHUNK = 64 * 1024   # read and written in chunks of this
# A form part's headers are a few hundred bytes; the photo's are looked for within this many after its boundary.
PART_HEADERS_CAP = 16 * 1024


class SpoolFailed(Exception):
    """The spool could not be written (OPS-8 R6: the disk full, a quota): `cause` is the OSError."""

    def __init__(self, cause: OSError):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause


class PhotoSpan(NamedTuple):
    """Where the `photo` form field is in a body: its filename; its part, from just after its boundary to the next
    boundary (or the body's end); and its bytes within that part."""
    filename: str
    part_start: int
    part_end: int
    start: int
    end: int


def _boundary(content_type: str) -> bytes | None:
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not content_type.lower().startswith("multipart/form-data") or m is None:
        return None
    return b"--" + m[1].encode()


def photo_span(content_type: str, body) -> PhotoSpan | None:
    """The `photo` field of a multipart body, found by searching, never by splitting: `body` is the spooled upload
    mapped from disk (D22), and a split would copy all of it into memory. None when the form has none."""
    boundary = _boundary(content_type)
    if boundary is None:
        return None
    at = body.find(boundary)
    while at != -1:
        part_start = at + len(boundary)
        at = body.find(boundary, part_start)
        part_end = len(body) if at == -1 else at
        head_end = body.find(b"\r\n\r\n", part_start, min(part_end, part_start + PART_HEADERS_CAP))
        if head_end == -1:
            continue
        disposition = re.search(rb"(?im)^content-disposition:(.*)$", body[part_start:head_end])
        if disposition is None or not re.search(rb';\s*name="photo"', disposition[1]):
            continue
        start, end = head_end + 4, part_end
        if end - start >= 2 and body[end - 2:end] == b"\r\n":   # the line break before the next boundary is the form's
            end -= 2
        plain = re.search(rb';\s*filename="([^"]*)"', disposition[1])
        encoded = re.search(rb";\s*filename\*=[^']*'[^']*'([^;\s]+)", disposition[1])   # RFC 5987, as werkzeug reads
        filename = unquote(encoded[1].decode("ascii", "replace")) if encoded else \
            plain[1].decode("utf-8", "replace") if plain else ""
        return PhotoSpan(filename, part_start, part_end, start, end) if filename else None
    return None


def photo_part_header(filename: str) -> bytes:
    """The forwarded photo part's headers (D21): the canonical photo under the visitor's name, kept to a safe alphabet
    because it goes into the header, with .jxl."""
    name = f"{re.sub(r'[^A-Za-z0-9._-]', '_', PurePath(filename).stem)[:100] or 'photo'}.jxl"
    return (f'\r\nContent-Disposition: form-data; name="photo"; filename="{name}"\r\n'
            "Content-Type: image/jxl\r\n\r\n").encode()


class SpooledBody:
    """The spooled upload, read back by byte range (os.pread) rather than mapped: once its checks are done its pages
    are the page cache's, never the process's, however long it waits (D22)."""

    def __init__(self, file, size: int):
        self.fd, self.size = file.fileno(), size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, span: slice) -> bytes:
        start, end, _ = span.indices(self.size)
        return os.pread(self.fd, max(0, end - start), start)


class ForwardedForm(NamedTuple):
    """The form sent on to the inference host (D21): the visitor's spooled body, with the canonical photo, from its own
    spooled file, in place of the `photo` field's part."""
    body: SpooledBody
    part: PhotoSpan
    canonical: object   # the canonical photo's file, open for reading

    @property
    def header(self) -> bytes:
        return photo_part_header(self.part.filename)

    @property
    def length(self) -> int:
        """Its Content-Length."""
        canonical_bytes = os.fstat(self.canonical.fileno()).st_size
        return self.part.part_start + len(self.header) + canonical_bytes + 2 + (len(self.body) - self.part.part_end)

    def pieces(self) -> Iterator[bytes]:
        """The form, chunk by chunk: the parts before the photo's, read from the spooled upload; the photo's part with
        the canonical photo, read from its own file; the parts after it."""
        body, part = self.body, self.part
        for at in range(0, part.part_start, CHUNK):
            yield body[at:min(part.part_start, at + CHUNK)]
        yield self.header
        self.canonical.seek(0)
        while chunk := self.canonical.read(CHUNK):
            yield chunk
        yield b"\r\n"
        for at in range(part.part_end, len(body), CHUNK):
            yield body[at:min(len(body), at + CHUNK)]


class Spool:
    """One request's files in the spool directory (/tmp, the unit's PrivateTmp: on disk, outside its MemoryMax),
    every one removed by close(), whatever the request's outcome. Each write that fails raises SpoolFailed."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.files: list = []   # (file, path)
        self.uploaded = None    # the upload's file, once read
        self.size = 0
        self.mapped: mmap.mmap | None = None

    def file(self, kind: str):
        """A new file in the spool, named for its kind."""
        try:
            fd, path = tempfile.mkstemp(prefix=f"coffee-cv-{kind}-", dir=self.directory)
        except OSError as exc:
            raise SpoolFailed(exc) from exc
        self.files.append((f := os.fdopen(fd, "w+b"), path))
        return f

    def upload(self, rfile, length: int):
        """The body, `length` bytes as sent, written here as it is read, in chunks, and mapped back for the checks;
        b"" when nothing came. Shorter than `length` only when the visitor stopped sending."""
        upload = self.file("upload")
        left = length
        while left > 0 and (chunk := rfile.read(min(CHUNK, left))):
            left -= len(chunk)
            self._write(upload, chunk)
        self._write(upload, b"")
        self.uploaded, self.size = upload, length - left
        if self.size == 0:
            return b""
        self.mapped = mmap.mmap(upload.fileno(), self.size, access=mmap.ACCESS_READ)
        return self.mapped

    def body(self) -> SpooledBody:
        """The checked upload, its mapping closed: from here read back by range, as it is needed."""
        if self.mapped is not None:
            self.mapped.close()
            self.mapped = None
        return SpooledBody(self.uploaded, self.size)

    def keep(self, kind: str, data: bytes):
        """`data` written to a file of its own, flushed, for reading back later."""
        f = self.file(kind)
        self._write(f, data)
        return f

    @staticmethod
    def _write(f, data: bytes) -> None:
        """`data` written and flushed (an empty write only flushes): the one place a spool write fails."""
        try:
            f.write(data)
            f.flush()
        except OSError as exc:
            raise SpoolFailed(exc) from exc

    def close(self) -> None:
        if self.mapped is not None:
            self.mapped.close()
            self.mapped = None
        for f, path in self.files:
            f.close()
            Path(path).unlink(missing_ok=True)
        self.files.clear()
