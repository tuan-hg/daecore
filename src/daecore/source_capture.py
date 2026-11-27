"""One authorized byte stream for admission, parsing, copying, and provenance."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import input_budget
from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES, TEXT_HEAD_BYTES
from daecore.file_read import FileChangedError, open_checked_regular
from daecore.input_budget import (
    DocumentLimitExceeded,
    charge,
    check_disk_reserve,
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


class SourceTooLarge(DocumentLimitExceeded):
    """The metadata that established the input exceeded its format's size limit."""

    def __init__(self, path, info: os.stat_result, limit: int):
        super().__init__(path, f'input byte limit exceeded ({limit_size(limit)})')
        self.info = info


def input_limit(path: Path | str) -> int | None:
    """The raw byte limit for this source format, including when a parser reads its copy."""
    suffix = Path(path).suffix.lower()
    if suffix in DOCUMENT_EXTRACTION_SUFFIXES:
        return document_input_limit(suffix)
    return input_budget.JSON_MAX_INPUT_BYTES if suffix == '.json' else None


def size_refusal(path, info: os.stat_result, *, max_bytes=None) -> SourceTooLarge | None:
    """Use the same size rule for a path observation and the checked open that follows it."""
    limit = input_limit(path) if max_bytes is None else max_bytes
    return SourceTooLarge(path, info, limit) if limit is not None and info.st_size > limit else None


def capture_source(path, *, root, destination=None, retain=False,
                   max_bytes=None) -> SourceCapture:
    """Bound work before reading and never follow growth beyond the opened size.

    A destination is an already exclusively created, caller-owned private file.
    Refuse an oversized file on the opened descriptor's metadata, before reading or hashing it.
    """
    with stage('read'), open_checked_regular(path, root=root) as fd:
        info = os.fstat(fd)
        result = _capture_open(fd, info, path, destination=destination, retain=retain,
                               max_bytes=max_bytes)
    return replace(result, stamp=ReadStamp(info.st_size, info.st_mtime_ns, file_identity(info), time.time_ns()))


def _capture_open(fd, info, path, *, destination, retain, max_bytes) -> SourceCapture:
    if refusal := size_refusal(path, info, max_bytes=max_bytes):
        raise refusal
    directory = Path(destination.name).parent if destination is not None else None
    if directory is not None:
        check_disk_reserve(directory, path, writing=info.st_size)
    if retain:
        charge(allocation=info.st_size * 12)
    digest = hashlib.sha256()
    head = bytearray()
    kept = bytearray() if retain else None
    position = 0
    while position < info.st_size:
        length = min(64 * 1024, info.st_size - position)
        if directory is not None:
            check_disk_reserve(directory, path, writing=length)
        block = os.read(fd, length)
        if not block:
            raise FileChangedError(f'{path}: source changed during capture')
        digest.update(block)
        if len(head) < TEXT_HEAD_BYTES:
            head.extend(block[:TEXT_HEAD_BYTES - len(head)])
        if kept is not None:
            kept.extend(block)
        if destination is not None:
            destination.write(block)
        position += len(block)
    if destination is not None:
        destination.flush()
    return SourceCapture(digest.hexdigest(), info.st_size, bytes(head), bytes(kept) if kept is not None else None)


__all__ = ['ReadStamp', 'SourceCapture', 'SourceTooLarge', 'capture_source', 'content_locality', 'file_identity',
           'input_limit', 'size_refusal']
