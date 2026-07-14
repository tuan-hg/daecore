"""Plain, pipe-safe CLI data emitters.

Human-facing status, progress, and diagnostics belong to :mod:`daecore.term`.
These helpers mark the complementary path: records and best-effort serialized
data written without styling or terminal-dependent behavior.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

_REPLACE_LOCKS: dict[str, threading.Lock] = {}
_REPLACE_LOCKS_GUARD = threading.Lock()


class AtomicPostPublishError(OSError):
    """Publication happened, so the caller must inspect before retrying."""


class DirectorySyncError(AtomicPostPublishError):
    """The destination was published, but POSIX directory fsync failed."""


class AtomicPublishCleanupError(AtomicPostPublishError):
    """The destination was published, but its temporary link was not removed."""


class AtomicPublishBusyError(TimeoutError):
    """Windows cross-process publication coordination timed out."""


class AtomicWriteInterrupted(KeyboardInterrupt):
    """A phase-labelled interrupt from :func:`write_text_atomic`."""

    def __init__(
        self,
        *,
        target: Path,
        phase: str,
        publication_state: str,
        cleanup_complete: bool,
    ) -> None:
        self.target = target
        self.phase = phase
        self.publication_state = publication_state
        self.cleanup_complete = cleanup_complete
        cleanup = "complete" if cleanup_complete else "incomplete"
        super().__init__(
            f"interrupted during {phase}; publication state {publication_state}; "
            f"temporary-file cleanup {cleanup}"
        )


def _replace_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path.resolve(strict=False)))
    with _REPLACE_LOCKS_GUARD:
        return _REPLACE_LOCKS.setdefault(key, threading.Lock())


def _publish_lock_path(path: Path) -> Path:
    key = os.path.normcase(str(path.resolve(strict=False))).encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    return Path(tempfile.gettempdir()) / "daecore-output-locks" / f"{digest}.lock"


@contextmanager
def _cross_process_publish_guard(path: Path) -> Iterator[None]:
    """Bound Windows final publication; POSIX atomic rename needs no guard."""
    if os.name != "nt":
        yield
        return
    from daecore.daemon.filelock import acquire_held_lock

    lock_path = _publish_lock_path(path)
    deadline = time.monotonic() + 5.0
    lock = acquire_held_lock(lock_path)
    while lock is None and time.monotonic() < deadline:
        time.sleep(0.01)
        lock = acquire_held_lock(lock_path)
    if lock is None:
        raise AtomicPublishBusyError(
            f"timed out coordinating atomic publication for {path}"
        )
    with lock:
        yield


def _fsync_parent_directory(path: Path) -> None:
    """Persist the publication directory entry on POSIX; Windows has no equivalent."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path.parent, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_temp_file(path: Path) -> None:
    """Remove an atomic-write temporary file, tolerating an absent path."""
    path.unlink(missing_ok=True)


def _cleanup_before_publication(temp_path: Path) -> bool:
    """Best-effort cleanup that never masks the original pre-publication fault."""
    try:
        _remove_temp_file(temp_path)
    except (OSError, KeyboardInterrupt):
        return False
    return True


def emit(
    value: object = "",
    *,
    stream: TextIO | None = None,
    end: str = "\n",
    flush: bool = False,
) -> None:
    """Write one plain value with print-compatible stream controls."""
    print(value, file=stream if stream is not None else sys.stdout, end=end, flush=flush)


def emit_json(value: Any, *, stream: TextIO | None = None) -> None:
    """Write stable, indented JSON without adding terminal chrome."""
    emit(json.dumps(value, indent=2, sort_keys=True), stream=stream)


def write_text_atomic(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    overwrite: bool = True,
) -> Path:
    """Atomically publish one fsynced text payload at ``path``.

    The unique temporary file lives beside the destination. The prior target
    stays intact until the payload is flushed and fsynced. ``overwrite=False``
    uses an atomic same-directory hard link, so only one creator wins. Windows
    final publication is bounded by a cross-process OS lock; POSIX publication
    fsyncs the parent directory after rename/link. A POSIX directory-sync
    failure raises :class:`DirectorySyncError` *after* the new target has been
    published, so callers must inspect it before retrying. Interrupts are
    re-raised as :class:`AtomicWriteInterrupted` with an explicit publication
    state. Exclusive publication removes its temporary hard link before the
    final parent-directory fsync, making both directory changes durable.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_temp = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    temp_path = Path(raw_temp)
    phase = "payload_write"
    publication_state = "not_published"
    cleanup_complete = False
    try:
        handle = os.fdopen(fd, "w", encoding=encoding, newline="")
        fd = -1  # ownership transferred to ``handle``
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # Payload construction stays concurrent. Only the final publication
        # and its durability acknowledgement are serialized.
        phase = "coordination"
        with _cross_process_publish_guard(target), _replace_lock(target):
            phase = "publication"
            if overwrite:
                os.replace(temp_path, target)
            else:
                os.link(temp_path, target)
            publication_state = "published"
            if not overwrite:
                phase = "temp_cleanup"
                try:
                    _remove_temp_file(temp_path)
                except OSError as exc:
                    # Persist the destination link even when its sibling temp
                    # link could not be removed. No unlink is attempted after
                    # this sync, because that would make cleanup non-durable.
                    phase = "directory_sync"
                    try:
                        _fsync_parent_directory(target)
                    except OSError as sync_exc:
                        exc.add_note(f"directory sync also failed: {sync_exc}")
                    raise AtomicPublishCleanupError(str(exc)) from exc
            cleanup_complete = True
            phase = "directory_sync"
            try:
                _fsync_parent_directory(target)
            except OSError as exc:
                raise DirectorySyncError(str(exc)) from exc
        return target
    except (AtomicPostPublishError, AtomicPublishBusyError):
        if publication_state == "not_published":
            _cleanup_before_publication(temp_path)
        raise
    except KeyboardInterrupt as exc:
        if phase == "publication":
            publication_state = "unknown"
        if publication_state in {"not_published", "unknown"}:
            cleanup_complete = _cleanup_before_publication(temp_path)
        else:
            # A post-publication interrupt must not trigger a new unlink after
            # the durability phase. Merely report whether cleanup had landed.
            cleanup_complete = cleanup_complete or not temp_path.exists()
        raise AtomicWriteInterrupted(
            target=target,
            phase=phase,
            publication_state=publication_state,
            cleanup_complete=cleanup_complete,
        ) from exc
    except BaseException:
        if publication_state == "not_published":
            _cleanup_before_publication(temp_path)
        raise
    finally:
        if fd >= 0:
            os.close(fd)


__all__ = [
    "AtomicPostPublishError",
    "AtomicPublishBusyError",
    "AtomicPublishCleanupError",
    "AtomicWriteInterrupted",
    "DirectorySyncError",
    "emit",
    "emit_json",
    "write_text_atomic",
]
