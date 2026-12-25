"""A build that a person starts goes before Daecore's own.

The generation lease fails fast. That is right between two automatic builders,
whose work runs again on its own, but wrong for a manual `daecore refresh` that
meets one. The command holds this lock for as long as it works. Automatic
builds see it at their cancellation points and give up the lease, keeping their
candidate, and the service starts no new index work until the lock is free. The
system frees it with its process, so a crash never leaves automatic work off.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore._exclusive_lock import LockHeldError, acquire_lease, read_holder, record_holder
from daecore.lock_wait import entered_when_free
from daecore.storage.index.generations.lease import GenerationLeaseHeldError

_CLAIM_SECONDS = 1.0
_held_here = False


def build_priority_path() -> Path:
    from daecore.paths import home

    return home() / 'build-priority.lock'


def manual_build_priority_requested_by_other() -> bool:
    """Whether another process has priority now. The one that has it asks too, and never stops its own build."""
    if _held_here:
        return False
    try:
        with acquire_lease(build_priority_path(), exclusive=False, create=False):
            return False
    except FileNotFoundError:
        return False
    except LockHeldError:
        return True


@contextmanager
def manual_build_priority(reason: str = 'manual refresh'):
    """Go before automatic builds for as long as this lasts. Refused while another process has priority."""
    global _held_here
    path = build_priority_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        try:
            # A check has the lock for an instant, so the first refusal does not mean that a command holds it.
            lock = held.enter_context(entered_when_free(lambda: acquire_lease(path, exclusive=True), seconds=_CLAIM_SECONDS))
        except LockHeldError as exc:
            raise GenerationLeaseHeldError(f'{read_holder(path) or "another process"} has build priority') from exc
        record_holder(lock, reason)
        _held_here = True
        try:
            yield
        finally:
            _held_here = False
