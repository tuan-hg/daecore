"""Stable errors and lock defaults for the canonical memory store."""

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05


class MemoryStoreWriteError(RuntimeError):
    """The canonical memory store could not confirm persistence."""


class MemoryStoreIntegrityError(RuntimeError):
    """Stored memory cannot be read completely under the current contract."""


class MemoryStoreLockTimeout(MemoryStoreWriteError, TimeoutError):
    """The canonical memory-store lock was not acquired before its deadline."""


__all__ = [
    "DEFAULT_LOCK_RETRY_INTERVAL_SECONDS",
    "DEFAULT_LOCK_TIMEOUT_SECONDS",
    "MemoryStoreIntegrityError",
    "MemoryStoreLockTimeout",
    "MemoryStoreWriteError",
]
