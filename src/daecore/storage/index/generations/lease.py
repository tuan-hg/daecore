"""Who may change an index's files: one builder at a time, and the single memory write it lets in."""
from __future__ import annotations

import os
import re
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import file_probe


class GenerationLeaseHeldError(RuntimeError):
    """Another process or thread owns the full generation lifecycle."""


_lease_registry_lock = threading.Lock()
_lease_registry: dict[str, threading.Lock] = {}
_LEASE_RETRY_SECONDS = 0.02
_MEMORY_TURN = '.projection.lock'
_MEMORY_WINDOW = '.projection-window.lock'
CONTROL_SUFFIXES = ('.generation.lock', _MEMORY_TURN, _MEMORY_WINDOW)
_owners = threading.local()


def generation_lease_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + '.generation.lock')


def _control(base: Path, suffix: str) -> Path:
    return base.with_name(base.name + suffix)


@contextmanager
def _projection_turn(base: Path, *, wait: float = 0):
    """Exclude a single served write. Never hold this across a model call."""
    from daecore._exclusive_lock import LockHeldError, acquire_lease

    deadline = time.monotonic() + wait
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(acquire_lease(_control(base, _MEMORY_TURN), exclusive=True))
                break
            except LockHeldError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise GenerationLeaseHeldError(f'memory projection active for {base}') from exc
                time.sleep(min(_LEASE_RETRY_SECONDS, remaining))
        yield


@contextmanager
def projection_window(base: str | Path):
    """Let the drainer update memory during an unsealed, whole-index rebuild.

    Only a thread owning the generation lease can open the window. Revocation
    precedes draining the last writer, so a busy queue cannot starve cutover.
    A standalone candidate constructor has no publication authority.
    """
    from uuid import uuid4

    from daecore._exclusive_lock import acquire_lease
    from daecore.storage.index.memory_journal import ProjectionJournal

    path = Path(base).resolve(strict=False)
    if path not in getattr(_owners, 'held', ()):
        yield None
        return
    token = uuid4().hex
    with ExitStack() as grant:
        with _projection_turn(path, wait=5):
            f = grant.enter_context(acquire_lease(_control(path, _MEMORY_WINDOW), exclusive=True))
            f.write(token.encode('ascii'))
            f.truncate()
            f.flush()
        try:
            yield ProjectionJournal(token)
        finally:
            grant.close()
            with _projection_turn(path, wait=5):
                pass


@contextmanager
def memory_projection_lease(base: str | Path):
    """Take the ordinary lease, or one journalled write approved by its owner."""
    from daecore.storage.index.memory_journal import ProjectionJournal

    path = Path(base).resolve(strict=False)
    with ExitStack() as stack:
        token = None
        try:
            stack.enter_context(generation_lease(path))
        except GenerationLeaseHeldError:
            stack.enter_context(_projection_turn(path))
            token = _open_window(path)
            if token is None:
                raise
        yield ProjectionJournal(token)


def _open_window(path: Path) -> str | None:
    """The token of the window that a builder holds open now. A file left there, also by a crash, is never a grant."""
    from daecore._exclusive_lock import LockHeldError, acquire_lease
    from daecore.private_files import control_descriptor

    window = _control(path, _MEMORY_WINDOW)
    try:
        with acquire_lease(window, exclusive=True, create=False):
            return None
    except FileNotFoundError:
        return None
    except LockHeldError:
        with control_descriptor(window) as descriptor:
            token = os.read(descriptor, 33)
    return token.decode('ascii') if re.fullmatch(rb'[0-9a-f]{32}', token) else None


def _try_generation_lease(local: threading.Lock, lock_path: Path) -> ExitStack | None:
    """The lease held in an open stack, or ``None`` while another thread or process holds it."""
    from daecore.daemon_lock import LockHeldError, acquire_exclusive

    if not local.acquire(blocking=False):
        return None
    held = ExitStack()
    held.callback(local.release)
    try:
        held.enter_context(acquire_exclusive(lock_path))
    except LockHeldError:
        held.close()
        return None
    except BaseException:
        held.close()
        raise
    return held


@contextmanager
def generation_lease(base: str | Path, *, wait_seconds: float = 0.0):
    """Own allocation through verification, pointer commit, and replay.

    A filename-only ``O_EXCL`` reservation does not serialize two builders:
    both can allocate from the same pointer generation before either commits.
    This lease combines an in-process mutex with the same OS-released file lock
    used by the daemon lifecycle, and callers hold it around the entire build.

    Builders take it failing fast. A caller that only needs the index to stay
    still, such as a correction's dependency check, passes ``wait_seconds`` to
    outlast a short holder like the search updater; a build outlasts the wait.
    """
    base_path = Path(base).resolve(strict=False)
    lock_path = generation_lease_path(base_path)
    with _lease_registry_lock:
        local = _lease_registry.setdefault(str(lock_path), threading.Lock())
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while (held := _try_generation_lease(local, lock_path)) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GenerationLeaseHeldError(f'generation lifecycle already active for {base_path}')
        time.sleep(min(_LEASE_RETRY_SECONDS, remaining))
    with held:
        # If the builder died inside a projection window, its last writer may
        # still be committing. No successor can start until that turn ends.
        if file_probe.path_exists(_control(base_path, _MEMORY_TURN)):
            with _projection_turn(base_path, wait=max(0, deadline - time.monotonic())):
                pass
        previous = getattr(_owners, 'held', ())
        _owners.held = (*previous, base_path)
        try:
            yield
        finally:
            _owners.held = previous
