"""Bounded ZIP and tar readers for release checks and frozen training inputs.

The ZIP end record is checked before ZipFile allocates its central directory.
The read cap also protects the second parse if a mutable input changes. Tar
extended headers are bounded before the standard parser reads their bodies;
sparse encodings are not part of either supported package format.
"""
import gzip
import hashlib
import os
import stat
import tarfile
import zipfile
import zlib
from contextlib import contextmanager, nullcontext
from pathlib import Path

MAX_METADATA_BYTES = 8 * 1024 * 1024
MAX_EXTENDED_HEADER_BYTES = 64 * 1024
MAX_ARCHIVE_ENTRIES = 20_000
MAX_MEMBER_BYTES = 128 * 1024 * 1024
MAX_EXPANDED_BYTES = 1024 * 1024 * 1024


class ArchiveLimitError(ValueError):
    """An archive cannot be inspected within its resource contract."""


class _ReadCap:
    def __init__(self, stream, *, total_limit=None):
        self.stream = stream
        self.remaining = total_limit

    def read(self, size=-1):
        if size > MAX_METADATA_BYTES:
            raise ArchiveLimitError('archive metadata read exceeds its byte budget')
        bound = MAX_METADATA_BYTES + 1 if size < 0 else size
        if self.remaining is not None:
            bound = min(bound, self.remaining + 1)
        data = self.stream.read(bound)
        if len(data) > MAX_METADATA_BYTES:
            raise ArchiveLimitError('archive metadata exceeds its byte budget')
        if self.remaining is not None:
            self.remaining -= len(data)
            if self.remaining < 0:
                raise ArchiveLimitError('archive expanded stream exceeds its byte budget')
        return data

    def seek(self, *args):
        return self.stream.seek(*args)

    def tell(self):
        return self.stream.tell()

    def seekable(self):
        return self.stream.seekable()


@contextmanager
def _regular_archive(path, maximum):
    path = Path(path)
    before = path.lstat()
    if (not stat.S_ISREG(before.st_mode) or getattr(before, 'st_file_attributes', 0) & 0x400
            or before.st_size > maximum):
        raise ArchiveLimitError('archive is not a regular file within its compressed byte budget')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0)
                         | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        def stamp(value):
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns
        if not stat.S_ISREG(opened.st_mode) or stamp(opened) != stamp(before):
            raise ArchiveLimitError('archive changed while it was opened')
        yield stream
        if stamp(os.fstat(stream.fileno())) != stamp(opened) or stamp(path.lstat()) != stamp(opened):
            raise ArchiveLimitError('archive changed during inspection')


@contextmanager
def bounded_zip(path, *, max_entries=None, max_member_bytes=None, max_expanded_bytes=None):
    entries = MAX_ARCHIVE_ENTRIES if max_entries is None else max_entries
    member_limit = MAX_MEMBER_BYTES if max_member_bytes is None else max_member_bytes
    total_limit = MAX_EXPANDED_BYTES if max_expanded_bytes is None else max_expanded_bytes
    with _regular_archive(path, total_limit + 2 * MAX_METADATA_BYTES) as raw:
        reader = _ReadCap(raw)
        end = zipfile._EndRecData(reader)
        if end is None:
            raise zipfile.BadZipFile('archive has no ZIP end record')
        if (end[zipfile._ECD_SIZE] > MAX_METADATA_BYTES
                or end[zipfile._ECD_ENTRIES_TOTAL] > entries
                or end[zipfile._ECD_DISK_NUMBER] != 0 or end[zipfile._ECD_DISK_START] != 0):
            raise ArchiveLimitError('ZIP central directory exceeds its metadata budget or spans volumes')
        with zipfile.ZipFile(reader) as archive:
            members = archive.infolist()
            if len(members) > entries:
                raise ArchiveLimitError('archive entry count exceeds its budget')
            total = 0
            for member in members:
                if member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                    raise ArchiveLimitError('archive uses an unsupported compression method')
                if member.file_size < 0 or member.file_size > member_limit:
                    raise ArchiveLimitError('archive member exceeds its expanded byte budget')
                total += member.file_size
                if total > total_limit:
                    raise ArchiveLimitError('archive expanded size exceeds its byte budget')
            yield archive


@contextmanager
def bounded_tar(path):
    headers = depth = expanded = metadata_read = retained_metadata = 0

    class LimitedInfo(tarfile.TarInfo):
        def _proc_member(self, archive):
            nonlocal headers, depth, expanded, metadata_read, retained_metadata
            headers += 1
            depth += 1
            try:
                if headers > MAX_ARCHIVE_ENTRIES or depth > 16:
                    raise ArchiveLimitError('tar metadata count or nesting exceeds its budget')
                metadata_read += 512
                if self.type in {tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                                  tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK}:
                    if self.size > MAX_EXTENDED_HEADER_BYTES:
                        raise ArchiveLimitError('tar extended header exceeds its byte budget')
                    metadata_read += self.size
                if metadata_read > MAX_METADATA_BYTES:
                    raise ArchiveLimitError('tar metadata exceeds its byte budget')
                result = super()._proc_member(archive)
                if depth == 1:
                    retained_metadata += (512 + 4 * (len(result.name) + len(result.linkname))
                                          + sum(64 + 4 * (len(key) + len(value))
                                                for key, value in result.pax_headers.items()))
                    if retained_metadata > MAX_METADATA_BYTES:
                        raise ArchiveLimitError('tar retained metadata exceeds its byte budget')
                    if result.size < 0 or result.size > MAX_MEMBER_BYTES:
                        raise ArchiveLimitError('archive member exceeds its expanded byte budget')
                    expanded += result.size
                    if expanded > MAX_EXPANDED_BYTES:
                        raise ArchiveLimitError('archive expanded size exceeds its byte budget')
                return result
            finally:
                depth -= 1

        def _proc_sparse(self, *_args, **_kwargs):
            raise ArchiveLimitError('sparse archive members are unsupported')

        _proc_gnusparse_00 = _proc_sparse
        _proc_gnusparse_01 = _proc_sparse
        _proc_gnusparse_10 = _proc_sparse

    framing = MAX_ARCHIVE_ENTRIES * 1024 + MAX_METADATA_BYTES
    with _regular_archive(path, MAX_EXPANDED_BYTES + framing) as raw:
        compressed = raw.read(2) == b'\x1f\x8b'
        raw.seek(0)
        try:
            with gzip.GzipFile(fileobj=raw) if compressed else nullcontext(raw) as decoded:
                reader = _ReadCap(decoded, total_limit=MAX_EXPANDED_BYTES + framing)
                with tarfile.open(fileobj=reader, mode='r|', tarinfo=LimitedInfo) as archive:
                    yield archive
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise tarfile.ReadError(str(exc)) from exc


def _chunks(stream, size):
    remaining = size
    while remaining:
        block = stream.read(min(remaining, 64 * 1024))
        if not block:
            raise ArchiveLimitError('archive member ended before its declared size')
        remaining -= len(block)
        yield block
    if stream.read(1):
        raise ArchiveLimitError('archive member exceeds its declared size')


def read_member(stream, size):
    """Read one admitted member in small blocks, requiring exact size."""
    if not 0 <= size <= MAX_MEMBER_BYTES:
        raise ArchiveLimitError('archive member exceeds its expanded byte budget')
    return b''.join(_chunks(stream, size))


def archive_identity(path):
    """Hash a stable archive without buffering it or following file growth."""
    framing = MAX_ARCHIVE_ENTRIES * 1024 + MAX_METADATA_BYTES
    with _regular_archive(path, MAX_EXPANDED_BYTES + framing) as stream:
        size = os.fstat(stream.fileno()).st_size
        digest = hashlib.sha256()
        for block in _chunks(stream, size):
            digest.update(block)
    return size, digest.hexdigest()
