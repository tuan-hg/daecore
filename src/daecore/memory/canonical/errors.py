"""Stable errors and lock defaults for the canonical memory store."""

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05


class MemoryStoreWriteError(RuntimeError):
    """The canonical memory store could not confirm persistence."""


class MemoryWriteTimeError(ValueError):
    """A local change would precede the retained state it changes."""

    code = 'write_time_before_state'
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
    "MemoryStoreIntegrityError",
    "MemoryStoreReadError",
    "MemoryQueryChanged",
    "MemoryStoreLockTimeout",
    "MemoryStoreWriteError",
    "MemoryWriteTimeError",
]
