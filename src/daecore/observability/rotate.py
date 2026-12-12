"""FIFO log rotation for append-only logs, serialized by :mod:`daecore.path_lock`.

Keeps at most `max_rolls` numbered suffixes (.1 = newest rotated,
.N = oldest). When a new append would push the file past `max_bytes`,
the oldest roll is dropped and each existing roll is bumped by one
before the live file is renamed to .1. The caller's line is then
appended to a fresh live file.

Append and rotation are one cross-process critical section. Atomic
individual renames are insufficient: without serialization, two writers
can both decide to rotate, move the same generations, and split or tear an
NDJSON line across files. Readers and read-modify-write maintenance paths
use the same lock when they need a coherent view of the active file plus
its rolls.
"""
from __future__ import annotations

import io
import json
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, path_lock
from daecore.private_files import control_descriptor, control_directory
from daecore.relay_support.diagnostics import stderr_note

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_ROLLS = 3


def append_with_rotation(
    path: Path,
    line: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_rolls: int = DEFAULT_MAX_ROLLS,
    lock_timeout_seconds: float = path_lock.DEFAULT_LOCK_TIMEOUT_SECONDS,
    on_evict: Callable[[Path], None] | None = None,
) -> None:
    """Append `line` to `path`, rotating FIFO when the file would exceed `max_bytes`.

    `line` must already include a trailing newline if one is desired; this
    helper does not add or strip newlines so callers retain full control
    over the line format.

    Rotation order (only when size threshold is exceeded):
      1. `on_evict(oldest)` when given, then delete `.{max_rolls}` if present.
      2. Rename `.{N}` to `.{N+1}` for N from max_rolls-1 down to 1.
      3. Rename the live file to `.1`.
      4. Append `line` to a new live file.

    ``on_evict`` runs inside the lock and must preserve the roll's content
    elsewhere before returning (archival). If it raises, rotation is skipped
    for this append — the roll is NOT deleted and the live file keeps
    growing — so retained telemetry is never lost to an archival failure.
    """
    path = Path(path)
    with path_lock.serialized_path(path, timeout_seconds=lock_timeout_seconds):
        _append_with_rotation_locked(
            path,
            line,
            max_bytes=max_bytes,
            max_rolls=max_rolls,
            on_evict=on_evict,
        )


def _append_with_rotation_locked(
    path: Path,
    line: str,
    *,
    max_bytes: int,
    max_rolls: int,
    on_evict: Callable[[Path], None] | None = None,
) -> None:
    """Append while the caller holds :func:`daecore.path_lock.serialized_path` for ``path``."""
    if max_bytes <= 0:
        raise ValueError('max_bytes must be positive')
    if max_rolls < 0:
        raise ValueError('max_rolls must not be negative')

    path = path.absolute()
    encoded = line.encode('utf-8', errors='replace')
    # The common case is one held directory walk and one write-only open; the
    # rotation path below holds the directory again for its renames.
    try:
        if _append_unless_full(path, encoded, max_bytes):
            return
    except FileNotFoundError:
        with control_directory(path.parent, create=True):
            pass
        if _append_unless_full(path, encoded, max_bytes):
            return
    with control_directory(path.parent, create=True) as parent:
        try:
            _rotate(path, max_rolls, on_evict=on_evict, parent=parent)
        except _EvictionFailed as exc:
            stderr_note(
                f'daecore rotate: kept {path.name} unrotated '
                f'(archival failed: {exc.__cause__})',
                bounded=True,
            )
        with control_descriptor(path, create=True, append=True) as fd:
            _append(fd, encoded)


def _append_unless_full(path: Path, encoded: bytes, max_bytes: int) -> bool:
    """Append when the line fits; False leaves the file untouched for rotation."""
    with control_descriptor(path, create=True, append=True) as fd:
        if os.fstat(fd).st_size + len(encoded) > max_bytes:
            return False
        _append(fd, encoded)
        return True


def _append(fd: int, encoded: bytes) -> None:
    with os.fdopen(fd, 'ab', closefd=False) as stream:
        stream.write(encoded)


class _EvictionFailed(RuntimeError):
    """The on_evict hook raised; rotation was skipped, nothing was deleted."""


def _check_generation(path: Path, info: os.stat_result) -> None:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & 0x400):
        raise OSError(f'log generation is linked or not a regular file: {path}')


def _rotate(
    path: Path,
    max_rolls: int,
    *,
    on_evict: Callable[[Path], None] | None = None,
    parent: int | None = None,
) -> None:
    """Perform the FIFO rename sequence for `path`."""
    def name(candidate):
        return candidate if os.name == 'nt' else candidate.name

    def remove(candidate):
        os.unlink(name(candidate), dir_fd=parent)

    def rename(source, destination):
        os.rename(name(source), name(destination), src_dir_fd=parent, dst_dir_fd=parent)

    # Refuse aliases before any callback can read a roll or rotation removes it.
    for candidate in (path, *(path.with_suffix(path.suffix + f'.{n}') for n in range(1, max_rolls + 1))):
        try:
            info = os.stat(name(candidate), dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            continue
        _check_generation(candidate, info)
    if max_rolls == 0:
        if on_evict is not None and file_probe.path_exists(path):
            try:
                on_evict(path)
            except Exception as exc:  # noqa: BLE001 - archival owns its errors
                raise _EvictionFailed('live file archival failed') from exc
        try:
            remove(path)
        except FileNotFoundError:
            pass
        return

    oldest = path.with_suffix(path.suffix + f'.{max_rolls}')
    if on_evict is not None and file_probe.path_exists(oldest):
        try:
            on_evict(oldest)
        except Exception as exc:  # noqa: BLE001 - archival owns its errors
            raise _EvictionFailed('oldest roll archival failed') from exc
    try:
        remove(oldest)
    except FileNotFoundError:
        pass

    for n in range(max_rolls - 1, 0, -1):
        src = path.with_suffix(path.suffix + f'.{n}')
        dst = path.with_suffix(path.suffix + f'.{n + 1}')
        try:
            rename(src, dst)
        except FileNotFoundError:
            pass

    try:
        rename(path, path.with_suffix(path.suffix + '.1'))
    except FileNotFoundError:
        pass


def _generations(path: Path, max_rolls: int) -> tuple[Path, ...]:
    if max_rolls < 0:
        raise ValueError('max_rolls must not be negative')
    rolls = (path.with_suffix(path.suffix + f'.{n}') for n in range(max_rolls, 0, -1))
    return (*rolls, path)


def rotated_log_paths(
    path: Path,
    *,
    max_rolls: int = DEFAULT_MAX_ROLLS,
    newest_first: bool = False,
) -> tuple[Path, ...]:
    """Return existing generations in chronological order.

    The default is oldest roll through active file. ``newest_first=True``
    reverses that order. Gaps are allowed because retention maintenance may
    remove a fully stale roll without renumbering the remaining generations.
    """
    existing = tuple(candidate for candidate in _generations(Path(path), max_rolls)
                     if file_probe.path_exists(candidate, follow_symlinks=False))
    return tuple(reversed(existing)) if newest_first else existing


class _Prefix(io.RawIOBase):
    """Bound even the text decoder's read-ahead to bytes present at capture."""

    def __init__(self, fd: int, size: int):
        self.fd = fd
        self.remaining = size

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.remaining or not len(buffer):
            return 0
        block = os.read(self.fd, min(len(buffer), self.remaining))
        if not block:
            raise OSError('event log truncated during snapshot read')
        buffer[:len(block)] = block
        self.remaining -= len(block)
        return len(block)


@dataclass(frozen=True, slots=True)
class LogSnapshot:
    """One pass over the pinned live generations, valid only inside log_snapshot."""

    ring: tuple[tuple[Path, int, int], ...]  # path, descriptor, byte limit
    archives: tuple[Path, ...]

    def lines(self, *, errors: str = 'strict') -> Iterator[tuple[Path, int, str]]:
        for path, fd, size in self.ring:
            stream = io.BufferedReader(_Prefix(fd, size), buffer_size=128 * 1024)
            with io.TextIOWrapper(stream, encoding='utf-8', errors=errors) as handle:
                for number, line in enumerate(handle, start=1):
                    yield path, number, line.rstrip('\r\n')

    def files(self) -> Iterator[tuple[int, int]]:
        """For fingerprinting, include immutable archives one at a time before the live ring."""
        for path in self.archives:
            with control_descriptor(path, share_delete=True) as fd:
                yield fd, os.fstat(fd).st_size
        for _, fd, size in self.ring:
            yield fd, size


def _match_ring(
    path: Path, max_rolls: int, opened: dict[Path, tuple[int, os.stat_result]],
) -> tuple[tuple[Path, int, int], ...] | None:
    # Only a fixed number of metadata probes under the writers' lock. The
    # trusted opens, including Windows access checks, are outside it too.
    ring = []
    with path_lock.serialized_path(path):
        for name in _generations(path, max_rolls):
            info = file_probe.path_stat(name, follow_symlinks=False)
            if info is None:
                continue
            _check_generation(name, info)
            if not info.st_ino:
                raise OSError(f'log generation has no file identity: {name}')
            if name not in opened or not os.path.samestat(info, opened[name][1]):
                return None
            ring.append((name, opened[name][0], info.st_size))
    return tuple(ring) if len(ring) == len(opened) else None


@contextmanager
def log_snapshot(path: Path, *, max_rolls: int = DEFAULT_MAX_ROLLS,
                 list_archives: Callable[[Path], tuple[Path, ...]] | None = None) -> Iterator[LogSnapshot]:
    """Pin the whole rotation ring at a single append boundary, then let writers proceed.

    A numbered name can change while opening the files. Verify every name,
    including gaps, before exposing any bytes. An open handle follows its file
    across subsequent renames or eviction. Only the append prefix is readable.
    """
    path = Path(path)
    for _ in range(3):
        candidates = rotated_log_paths(path, max_rolls=max_rolls)
        if not candidates:
            # Once the persistent lock exists a rotation can hide every name
            # between probes. A home never written to must stay untouched.
            archives = list_archives(path) if list_archives is not None else ()
            if not file_probe.path_exists(path_lock.lock_path_for(path), follow_symlinks=False):
                yield LogSnapshot((), archives)
                return
        with ExitStack() as stack:
            opened = {}
            try:
                for name in candidates:
                    fd = stack.enter_context(control_descriptor(name, share_delete=True))
                    opened[name] = fd, os.fstat(fd)
            except FileNotFoundError:
                continue
            ring = _match_ring(path, max_rolls, opened)
            if ring is None:
                continue
            archives = ()
            if list_archives is not None:
                # Only rotation can add to the archive. Bracket its unbounded
                # listing with the same live identities; tail growth is fine.
                archives = list_archives(path)
                ring = _match_ring(path, max_rolls, opened)
                if ring is None:
                    continue
            yield LogSnapshot(ring, archives)
            return
    raise OSError(f'log snapshot unavailable after repeated rotation: {path}')


def decode_line(text: str) -> object:
    """One retained log line as JSON. A line nested too deeply for the decoder cannot be decoded, like any
    other bad JSON, so it raises ValueError too, never RecursionError."""
    try:
        return json.loads(text)
    except RecursionError as exc:
        raise ValueError('the line is nested too deeply to decode') from exc


def read_rotated_lines(
    path: Path,
    *,
    max_rolls: int = DEFAULT_MAX_ROLLS,
    tail: int | None = None,
    errors: str = 'strict',
) -> list[tuple[Path, int, str]]:
    """Read a coherent active+roll snapshot.

    Each tuple is ``(physical_path, one_based_line_number, line_without_newline)``.
    ``tail`` applies across the logical stream rather than independently to
    each generation.
    """
    with log_snapshot(path, max_rolls=max_rolls) as snapshot:
        rows = list(snapshot.lines(errors=errors))
    if tail is None:
        return rows
    if tail <= 0:
        return []
    return rows[-tail:]


__all__ = [
    'decode_line',
    'DEFAULT_MAX_BYTES',
    'DEFAULT_MAX_ROLLS',
    'LogSnapshot',
    'append_with_rotation',
    'log_snapshot',
    'read_rotated_lines',
    'rotated_log_paths',
]
