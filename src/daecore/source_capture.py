"""One authorized byte stream for admission, parsing, copying, and provenance."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.file_read import FileChangedError, open_checked_regular
from daecore.input_budget import (
    JSON_MAX_INPUT_BYTES,
    CaptureBudget,
    DocumentLimitExceeded,
    charge,
    document_input_limit,
    limit_size,
)
from daecore.stage_timings import stage


@dataclass(frozen=True)
class ReadStamp:
    """The opened file's size, modified time and identity, and when its capture finished."""

    size: int
    mtime_ns: int
    identity: str | None
    read_at_ns: int


@dataclass(frozen=True)
class SourceCapture:
    sha256: str
    size: int
    head: bytes
    data: bytes | None
    # Taken from the descriptor the bytes came from, once the checked read has closed it.
    stamp: ReadStamp | None = None


def file_identity(info: os.stat_result) -> str | None:
    """The platform's identity of a file (volume and file number), where the system reports one."""
    return f'{info.st_dev:x}:{info.st_ino:x}' if info.st_ino else None


# Windows marks a file whose content a cloud provider keeps elsewhere: offline, recalled on open, recalled on
# a read of its data. macOS marks such a file as dataless.
_WINDOWS_NOT_LOCAL = 0x1000 | 0x40000 | 0x400000
_MACOS_DATALESS = 0x40000000


def content_locality(info: os.stat_result) -> str:
    """Whether a file's content is on this device, from its metadata alone, so asking never downloads it."""
    attributes = getattr(info, 'st_file_attributes', 0) or 0
    flags = getattr(info, 'st_flags', 0) or 0
    return 'nonlocal' if attributes & _WINDOWS_NOT_LOCAL or flags & _MACOS_DATALESS else 'local'


def capture_source(path, *, root, budget=None, destination=None, retain=False,
                   max_bytes=None) -> SourceCapture:
    """Bound work before reading and never follow growth beyond the opened size.

    A destination is an already exclusively created, caller-owned private file.
    A file over its format's input limit is never read. Copying or keeping it,
    or exceeding an explicit ``max_bytes``, raises; a plain hash names it by its
    size, so every inventory of the unchanged file agrees.
    """
    with stage('read'), open_checked_regular(path, root=root) as fd:
        info = os.fstat(fd)
        result = _capture_open(fd, info, path, budget=budget, destination=destination, retain=retain,
                               max_bytes=max_bytes)
    return replace(result, stamp=ReadStamp(info.st_size, info.st_mtime_ns, file_identity(info), time.time_ns()))


def _capture_open(fd, info, path, *, budget, destination, retain, max_bytes) -> SourceCapture:
    explicit = max_bytes is not None
    if max_bytes is None and Path(path).suffix.lower() == '.json':
        max_bytes = JSON_MAX_INPUT_BYTES
    if max_bytes is None and Path(path).suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
        max_bytes = document_input_limit(Path(path).suffix.lower())
    if max_bytes is not None and info.st_size > max_bytes:
        if explicit or destination is not None or retain:
            raise DocumentLimitExceeded(path, f'input byte limit exceeded ({limit_size(max_bytes)})')
        identity = hashlib.sha256(b'daecore over-limit input\0%d' % info.st_size).hexdigest()
        return SourceCapture(identity, info.st_size, b'', None)
    budget = budget or CaptureBudget(Path(destination.name).parent if destination is not None else None)
    budget.reserve(info.st_size, path, copied=destination is not None and budget.directory is not None)
    if destination is not None and budget.directory is None:
        # A read-only admission plan can need one temporary document input
        # copy. Charge its read to the plan and its disk to the copy's lease.
        CaptureBudget(Path(destination.name).parent).reserve(info.st_size, path, copied=True)
    if retain:
        charge(allocation=info.st_size * 12)
    digest = hashlib.sha256()
    head = bytearray()
    kept = bytearray() if retain else None
    position = 0
    while position < info.st_size:
        budget.check(path)
        block = os.read(fd, min(64 * 1024, info.st_size - position))
        if not block:
            raise FileChangedError(f'{path}: source changed during capture')
        digest.update(block)
        if len(head) < 32768:
            head.extend(block[:32768 - len(head)])
        if kept is not None:
            kept.extend(block)
        if destination is not None:
            destination.write(block)
        position += len(block)
    if destination is not None:
        destination.flush()
    return SourceCapture(digest.hexdigest(), info.st_size, bytes(head), bytes(kept) if kept is not None else None)


__all__ = ['ReadStamp', 'SourceCapture', 'capture_source', 'content_locality', 'file_identity']
