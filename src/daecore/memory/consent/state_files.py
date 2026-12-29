"""Daecore's own files about agent memory: how a problem with one is reported, and one writer at a time."""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from daecore.held_lock import acquire_held_lock
from daecore.paths import home

_LOCK_TIMEOUT_SECONDS = 5.0
_SOURCE_LOCKS_GUARD = threading.Lock()
_SOURCE_LOCKS: dict[str, threading.RLock] = {}
_HELD_HERE = threading.local()


class AgentMemoryFileError(RuntimeError):
    """One of these files cannot be used. ``repair`` is the command that helps, where one does."""

    def __init__(self, problem: str, *, repair: str | None = None) -> None:
        self.problem, self.repair = problem, repair
        super().__init__(problem if repair is None else f'{problem}; run `{repair}`')


class SourceConsentError(ValueError):
    """A source cannot be connected, disconnected or changed as asked. ``repair`` is the command that helps, where
    the problem names one."""

    def __init__(self, problem: str, *, repair: str | None = None) -> None:
        self.repair = repair
        super().__init__(problem)


class SourceTransitionBusy(RuntimeError):
    """An admitted background unit must give up its turn before waiting for a source."""


@contextmanager
def state_write_guard(path: Path, thread_lock: AbstractContextManager) -> Iterator[None]:
    """Serialize the writers of one agent-memory file."""
    with thread_lock:
        lock_path = path.with_suffix('.lock')
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while (held := acquire_held_lock(lock_path)) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'timed out waiting for the agent memory lock {lock_path}')
            time.sleep(0.01)
        with held:
            yield


@contextmanager
def source_transition_guard(source_id: str) -> Iterator[None]:
    """Serialize one source's transitions; a nested call by the holder enters at once."""
    held: set[str] = _HELD_HERE.__dict__.setdefault('sources', set())
    if source_id in held:
        yield
        return
    lock_path = home() / 'native-source-transitions' / f'{source_id}.state'
    entered = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with state_write_guard(lock_path, _turn(source_id)):
            entered = True
            held.add(source_id)
            try:
                yield
            finally:
                held.discard(source_id)
    except (OSError, TimeoutError) as exc:
        if entered:
            raise
        raise SourceConsentError(f'native source {source_id} is busy or unavailable: {exc}') from exc


def _turn(source_id: str) -> AbstractContextManager:
    """This process's lock for the source.

    A full import holds the guard between file-sized mutation units. Waiting
    for it inside an admitted watcher or disconnection would keep maintenance
    from draining that unit while the import waits for admission to reopen.
    """
    from daecore.operations.context import current_operation_context
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    with _SOURCE_LOCKS_GUARD:
        thread_lock = _SOURCE_LOCKS.setdefault(source_id, threading.RLock())
    current = current_operation_context()
    admitted = (current is not None
                and current.descriptor.operation_type == BACKGROUND_ENTRYPOINT_OPERATION_TYPES['native-memory-sync'])
    return _try_lock(thread_lock) if admitted else thread_lock


@contextmanager
def _try_lock(thread_lock: threading.RLock) -> Iterator[None]:
    if not thread_lock.acquire(blocking=False):
        raise SourceTransitionBusy
    try:
        yield
    finally:
        thread_lock.release()


__all__ = [
    'AgentMemoryFileError',
    'SourceConsentError',
    'SourceTransitionBusy',
    'source_transition_guard',
    'state_write_guard',
]
