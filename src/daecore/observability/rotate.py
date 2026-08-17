"""FIFO log-rotation and serialization helpers for append-only logs.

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

import errno
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_ROLLS = 3
DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_LOCK_DEPTH = threading.local()


def append_with_rotation(
    path: Path,
    line: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_rolls: int = DEFAULT_MAX_ROLLS,
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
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
    with serialized_path(path, timeout_seconds=lock_timeout_seconds):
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
    """Append while the caller holds :func:`serialized_path` for ``path``."""
    if max_bytes <= 0:
        raise ValueError('max_bytes must be positive')
    if max_rolls < 0:
        raise ValueError('max_rolls must not be negative')

    path.parent.mkdir(parents=True, exist_ok=True)

    encoded = line.encode('utf-8', errors='replace')

    try:
        current_size = path.stat().st_size
    except FileNotFoundError:
        current_size = 0

    if current_size + len(encoded) > max_bytes:
        try:
            _rotate(path, max_rolls, on_evict=on_evict)
        except _EvictionFailed as exc:
            print(
                f'daecore rotate: kept {path.name} unrotated '
                f'(archival failed: {exc.__cause__})',
                file=sys.stderr,
            )

    with path.open('a', encoding='utf-8') as fh:
        fh.write(line)


class _EvictionFailed(RuntimeError):
    """The on_evict hook raised; rotation was skipped, nothing was deleted."""


def _rotate(
    path: Path,
    max_rolls: int,
    *,
    on_evict: Callable[[Path], None] | None = None,
) -> None:
    """Perform the FIFO rename sequence for `path`."""
    if max_rolls == 0:
        if on_evict is not None and path.exists():
            try:
                on_evict(path)
            except Exception as exc:  # noqa: BLE001 - archival owns its errors
                raise _EvictionFailed('live file archival failed') from exc
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return

    oldest = path.with_suffix(path.suffix + f'.{max_rolls}')
    if on_evict is not None and oldest.exists():
        try:
            on_evict(oldest)
        except Exception as exc:  # noqa: BLE001 - archival owns its errors
            raise _EvictionFailed('oldest roll archival failed') from exc
    try:
        oldest.unlink()
    except FileNotFoundError:
        pass

    for n in range(max_rolls - 1, 0, -1):
        src = path.with_suffix(path.suffix + f'.{n}')
        dst = path.with_suffix(path.suffix + f'.{n + 1}')
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            pass

    try:
        os.rename(path, path.with_suffix(path.suffix + '.1'))
    except FileNotFoundError:
        pass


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
    if max_rolls < 0:
        raise ValueError('max_rolls must not be negative')
    path = Path(path)
    candidates = [
        path.with_suffix(path.suffix + f'.{roll}')
        for roll in range(max_rolls, 0, -1)
    ]
    candidates.append(path)
    existing = tuple(candidate for candidate in candidates if candidate.exists())
    return tuple(reversed(existing)) if newest_first else existing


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
    path = Path(path)
    # Preserve read-only zero-state behavior: inspecting an absent log must
    # not create its parent or a lock sidecar.
    if not rotated_log_paths(path, max_rolls=max_rolls):
        return []
    with serialized_path(path):
        rows: list[tuple[Path, int, str]] = []
        for segment in rotated_log_paths(path, max_rolls=max_rolls):
            with segment.open('r', encoding='utf-8', errors=errors) as handle:
                rows.extend(
                    (segment, line_number, raw.rstrip('\r\n'))
                    for line_number, raw in enumerate(handle, start=1)
                )
    if tail is None:
        return rows
    if tail <= 0:
        return []
    return rows[-tail:]


def truncate_rotated_log(
    path: Path,
    *,
    max_rolls: int = DEFAULT_MAX_ROLLS,
) -> None:
    """Clear the active log and remove every numbered roll atomically to writers."""
    path = Path(path)
    with serialized_path(path):
        for segment in rotated_log_paths(path, max_rolls=max_rolls):
            if segment == path:
                continue
            try:
                segment.unlink()
            except FileNotFoundError:
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8'):
            pass


@contextmanager
def serialized_path(
    path: Path,
    *,
    timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Serialize access to one path across threads and processes.

    A persistent hidden sibling lock file is used; the data file itself is
    never locked, so atomic replacement remains available on Windows.
    Re-entry by the same thread is supported.
    """
    path = Path(path)
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    thread_lock = _thread_lock_for(key)
    if not thread_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise TimeoutError(
            errno.ETIMEDOUT,
            f'timed out waiting for telemetry lock for {path}',
        )

    depths = getattr(_LOCK_DEPTH, 'paths', None)
    if depths is None:
        depths = {}
        _LOCK_DEPTH.paths = depths
    depth = depths.get(key, 0)
    depths[key] = depth + 1
    try:
        if depth:
            yield
            return
        lock_path = path.with_name(f'.{path.name}.lock')
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with _cross_process_lock(lock_path, deadline=deadline):
            yield
    finally:
        next_depth = depths.get(key, 1) - 1
        if next_depth:
            depths[key] = next_depth
        else:
            depths.pop(key, None)
        thread_lock.release()


def _thread_lock_for(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def _cross_process_lock(path: Path, *, deadline: float) -> Iterator[None]:
    handle = path.open('a+b')
    locked = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        while True:
            handle.seek(0)
            try:
                _lock_one_byte(handle)
                locked = True
                break
            except OSError as exc:
                if not _lock_is_busy(exc):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        errno.ETIMEDOUT,
                        f'timed out waiting for telemetry lock {path}',
                    ) from exc
                time.sleep(0.01)
        yield
    finally:
        if locked:
            handle.seek(0)
            _unlock_one_byte(handle)
        handle.close()


def _lock_one_byte(handle) -> None:
    if os.name == 'nt':
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_one_byte(handle) -> None:
    if os.name == 'nt':
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _lock_is_busy(exc: OSError) -> bool:
    return (
        exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}
        or getattr(exc, 'winerror', None) in {32, 33, 36}
    )


__all__ = [
    'DEFAULT_LOCK_TIMEOUT_SECONDS',
    'DEFAULT_MAX_BYTES',
    'DEFAULT_MAX_ROLLS',
    'append_with_rotation',
    'read_rotated_lines',
    'rotated_log_paths',
    'serialized_path',
    'truncate_rotated_log',
]
