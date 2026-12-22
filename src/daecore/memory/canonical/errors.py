"""Stable errors, lock defaults and the projection retry budget for the canonical memory store."""
from __future__ import annotations

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_LOCK_RETRY_INTERVAL_SECONDS = 0.05

MAX_PROJECTION_ATTEMPTS = 5
"""Retry budget per obligation before the drainer stops re-attempting it.

A record whose content deterministically breaks projection would otherwise be
retried every poll cycle forever. At the cap the drainer skips the row; it
stays visible to diagnostics (doctor / health read the outbox uncapped), and
the record itself remains canonical in the store.
"""


class ProjectionAlreadyPending(RuntimeError):
    """An earlier instance of this identity still has a search update to finish."""


class MemoryStoreWriteError(RuntimeError):
    """The canonical memory store could not confirm persistence."""


class MemoryRecoveryRequired(MemoryStoreWriteError):
    """This ordinary write was refused before an unfinished exclusion could race it."""

    code = 'memory_recovery_required'
    retryable = True

    def __init__(self):
        super().__init__('Memory exclusion recovery is required before another write; this attempt changed no memory.')


class CancellationRecoveryPending(MemoryStoreWriteError):
    """A durable cancellation decision must finish before ordinary work resumes."""

    code = 'correction_recovery_pending'
    retryable = True

    def __init__(self, correction_id: str, generation: int):
        super().__init__(
            'The correction cancellation was accepted and must finish recovery. '
            'Retry the identical call; a different correction cannot bypass the pending decision.'
        )
        self.correction_id = correction_id
        self.generation = generation


class MemoryWriteTimeError(ValueError):
    """A local change would precede the retained state it changes."""

    code = 'write_time_before_state'
    retryable = False

    def __init__(self, message: str, *, record_id: str | None = None, at=None, latest=None):
        super().__init__(message)
        self.record_id, self.at, self.latest = record_id, at, latest

    @classmethod
    def precedes(cls, record_id: str, at, latest) -> MemoryWriteTimeError:
        """The refusal for a change at ``at`` to ``record_id``, whose retained state is at ``latest``."""
        from daecore.time_utils import format_time

        error = cls('', record_id=record_id, at=at, latest=latest)
        error.args = (error.describe(format_time),)
        return error

    def describe(self, show) -> str:
        """This refusal with its two times rendered by ``show``."""
        if self.at is None or self.latest is None:
            return str(self)
        return (f'the clock time {show(self.at)} precedes retained state at {show(self.latest)} '
                f'for {self.record_id}; no change was saved. Correct the clock or wait until that time. '
                'Existing timestamps were preserved.')


class MemoryRetiredError(ValueError):
    """An exact-content write would revive a retired revision."""

    code = 'memory_retired'
    retryable = False

    def __init__(self, message: str, *, retirement: dict | None = None):
        super().__init__(message)
        self.retirement = retirement


class MemoryStoreIntegrityError(RuntimeError):
    """Stored memory cannot be read completely under the current contract."""


class MemoryStoreReadError(RuntimeError):
    """A canonical read failed independently of the derived retrieval index."""


class MemoryQueryChanged(RuntimeError):
    """Records changed while a query was reading its canonical snapshot."""


class NameReviewChanged(ValueError):
    """A code reference's disappearance changed since the reader saw it: the published check no longer shows the
    disappearance the request echoed for each of ``name_keys``."""

    def __init__(self, name_keys):
        super().__init__('a code reference returned or disappeared again since it was read')
        self.name_keys = tuple(name_keys)


class MemoryStoreLockTimeout(MemoryStoreWriteError, TimeoutError):
    """The canonical memory-store lock was not acquired before its deadline."""


class MemoryStoreLockError(OSError):
    """Taking a canonical store lock failed for a reason other than another holder.

    The acquisition admitted none of the work it guards; what ran before it is
    the caller's to account for. Waiting cannot cure it, so it never reads as busy.
    """

    @classmethod
    def from_fault(cls, what: str, exc: OSError) -> MemoryStoreLockError:
        """``what`` failed because of ``exc``, keeping its numeric cause."""
        winerror = getattr(exc, 'winerror', None)
        if exc.errno is None and winerror is None:
            # A Windows control-file open raises with pywin32's error, which is
            # no OSError, as the cause; given its code, OSError derives the errno.
            winerror = getattr(exc.__cause__, 'winerror', None)
            if winerror is None:
                return cls(f'{what}: {exc}')
        return cls(exc.errno, f'{what}: {exc.strerror or exc}', None, winerror)


__all__ = [
    "CancellationRecoveryPending",
    "DEFAULT_LOCK_RETRY_INTERVAL_SECONDS",
    "DEFAULT_LOCK_TIMEOUT_SECONDS",
    "MAX_PROJECTION_ATTEMPTS",
    "MemoryStoreIntegrityError",
    "NameReviewChanged",
    "MemoryStoreReadError",
    "MemoryQueryChanged",
    "MemoryRecoveryRequired",
    "MemoryRetiredError",
    "MemoryStoreLockError",
    "MemoryStoreLockTimeout",
    "MemoryStoreWriteError",
    "MemoryWriteTimeError",
]
