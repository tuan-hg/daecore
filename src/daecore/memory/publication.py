"""The exclusion state observed by a content read or committed local result."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from threading import get_ident

from daecore import file_probe, read_posture
from daecore.memory.canonical.erasure_ledger import (
    ErasureAuthority,
    LedgerReader,
    daecore_home_for,
    erasure_ledger_path,
)
from daecore.operations.context import current_operation_context
from daecore.operations.lease import acquire_content_publication_lease


def exclusion_generation(home, floor, *, key_config=None, master_key=None, ledger: LedgerReader | None = None):
    """Require a captured canonical view to have applied all current decisions."""
    if not file_probe.path_exists(erasure_ledger_path(home)):
        if floor:
            raise RuntimeError('exclusion authority is missing')
        return 0
    with (ledger.read(home, key_config=key_config) if ledger is not None else
          ErasureAuthority.open(home, key_config=key_config, master_key=master_key, read_only=True)) as authority:
        if authority.pending_cancellations():
            raise RuntimeError('cancellation recovery is pending')
        generation = authority.generation()
        if generation != floor:
            raise RuntimeError('the canonical view and exclusion authority need recovery')
        return generation


def _generation(config, home, floor, ledger):
    if daecore_home_for(config).resolve() != home:
        raise RuntimeError('the prepared response belongs to another home')
    return exclusion_generation(home, floor(), key_config=config, ledger=ledger)


@dataclass(frozen=True)
class PublicationStamp:
    config: object
    home: Path
    generation: int
    floor: Callable[[], int]
    validate: Callable[[], None] | None = None
    ledger: LedgerReader | None = None

    def is_current(self):
        if self.validate is not None:
            self.validate()
        return _generation(self.config, self.home, self.floor, self.ledger) == self.generation


@dataclass(frozen=True)
class _Preparation:
    stamp: PublicationStamp
    context: object
    commit_sequence: int


_current: ContextVar[_Preparation | None] = ContextVar('content_preparation', default=None)
_coordination = ContextVar('content_publication_coordination', default=None)


@contextmanager
def _coordinated(*, exclusive, timeout_seconds=5.0):
    """Nested work on the owning thread shares one publication lease.

    A copied worker context cannot borrow another thread's lease. Upgrading a
    shared lease would wait on itself, so exclusion owners enter exclusively
    before any canonical/index lock.
    """
    parent = _coordination.get()
    if parent is not None and parent[0] == get_ident() and parent[1].active:
        if exclusive and not parent[1].exclusive:
            raise RuntimeError('exclusion publication must precede ordinary memory writing')
        yield parent[1].exclusive
        return
    lease = acquire_content_publication_lease(exclusive=exclusive, timeout_sec=timeout_seconds)
    if lease is None:
        raise TimeoutError('content publication is busy; retry after exclusion recovery')
    with lease:
        token = _coordination.set((get_ident(), lease))
        try:
            yield exclusive
        finally:
            _coordination.reset(token)


@contextmanager
def preparation_scope(config, store):
    frozen = read_posture.current()
    observed = store.database.erasure_generation_floor() if store is not None else 0
    if frozen is not None or store is None:
        # Snapshot SQL belongs to its worker; FrozenReads owns its live proof.
        def floor():
            return observed
    else:
        floor = store.database.publication_generation_floor
    home = daecore_home_for(config).resolve()
    ledger = store.database.ledger if frozen is None and store is not None else None
    stamp = PublicationStamp(config, home, _generation(config, home, floor, ledger), floor,
                             frozen.check_response if frozen is not None else None, ledger)
    context = current_operation_context()
    marker = context.content_commit if context is not None else None
    token = _current.set(_Preparation(stamp, context, marker[2] if marker is not None else 0))
    try:
        yield
    finally:
        _current.reset(token)


def current_stamp():
    preparation = _current.get()
    if preparation is None:
        return None
    marker = preparation.context.content_commit if preparation.context is not None else None
    stamp = preparation.stamp
    if marker is not None and marker[0] == str(stamp.home) and marker[2] > preparation.commit_sequence:
        return replace(stamp, generation=marker[1])
    return stamp


@contextmanager
def checked_handoff(check):
    """Hold the common gate from the final proof through the actual write."""
    with _coordinated(exclusive=False):
        yield check()


def content_handoff(stamp):
    """Pin an actual stdout or file handoff; callers flush before leaving."""
    return checked_handoff(stamp.is_current)


@contextmanager
def exclusive_publication(*, timeout_seconds=5.0):
    """Drain prepared content before an offline replacement changes authority."""
    with _coordinated(exclusive=True, timeout_seconds=timeout_seconds):
        yield


@contextmanager
def mutation_publication(config, database, *, timeout_seconds):
    """Keep ordinary writers outside an admitted but unfinished exclusion.

    The shared lease spans the canonical writer, closing the gap after an
    earlier request-readiness check. The exclusive recovery owner already
    holds that lease and applies its sealed decision before reopening work.

    Yields the check that refuses a writer while an exclusion is unfinished.
    The writer runs it once it holds the store's writer lock: the check reads
    the store's own connection, which threads share, and a write that another
    thread rolls back would cut a read made outside that lock short.
    """
    from daecore.memory.canonical.errors import MemoryRecoveryRequired, MemoryStoreLockTimeout

    with ExitStack() as resources:
        try:
            recovering = resources.enter_context(_coordinated(exclusive=False, timeout_seconds=timeout_seconds))
        except TimeoutError as exc:
            raise MemoryStoreLockTimeout('timed out waiting for memory exclusion recovery') from exc

        def admit() -> None:
            if recovering:
                return
            try:
                exclusion_generation(daecore_home_for(config), database.erasure_generation_floor(), key_config=config,
                                     ledger=database.ledger)
            except RuntimeError as exc:
                raise MemoryRecoveryRequired() from exc

        yield admit
