"""Stable errors, lock defaults and the projection retry budget for the canonical memory store."""

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05

MAX_PROJECTION_ATTEMPTS = 5
"""Retry budget per obligation before the drainer stops re-attempting it.

A record whose content deterministically breaks projection would otherwise be
retried every poll cycle forever. At the cap the drainer skips the row; it
stays visible to diagnostics (doctor / health read the outbox uncapped), and
the record itself remains canonical in the store.
"""


class MemoryStoreWriteError(RuntimeError):
    """The canonical memory store could not confirm persistence."""


class MemoryWriteTimeError(ValueError):
    """A local change would precede the retained state it changes."""

    code = 'write_time_before_state'
    retryable = False


class MemoryRetiredError(ValueError):
    """An exact-content write would revive a retired revision."""

    code = 'memory_retired'
    retryable = False


class MemoryStoreIntegrityError(RuntimeError):
    """Stored memory cannot be read completely under the current contract."""


class MemoryStoreReadError(RuntimeError):
    """A canonical read failed independently of the derived retrieval index."""


class MemoryQueryChanged(RuntimeError):
    """Records changed while a query was reading its canonical snapshot."""


class MemoryStoreLockTimeout(MemoryStoreWriteError, TimeoutError):
    """The canonical memory-store lock was not acquired before its deadline."""


__all__ = [
    "DEFAULT_LOCK_RETRY_INTERVAL_SECONDS",
    "DEFAULT_LOCK_TIMEOUT_SECONDS",
    "MAX_PROJECTION_ATTEMPTS",
    "MemoryStoreIntegrityError",
    "MemoryStoreReadError",
    "MemoryQueryChanged",
    "MemoryRetiredError",
    "MemoryStoreLockTimeout",
    "MemoryStoreWriteError",
    "MemoryWriteTimeError",
]
