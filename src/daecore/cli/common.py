"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import term


def shown_error(error: BaseException) -> str:
    """An error's message as the command line shows it: the times a clock refusal or a busy store's
    holder carries in local time, any other message as written.

    A failure that wraps such a refusal, quoting its text and raised from it, shows that quote in
    local time too.
    """
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import MemoryWriteTimeError
    from daecore.time_utils import calendar

    timed = MemoryWriteTimeError | StoreAccessBusyError
    if isinstance(error, timed):
        return error.describe(calendar().show)
    text, cause = str(error), error.__cause__
    if isinstance(cause, timed) and str(cause) in text:
        return text.replace(str(cause), cause.describe(calendar().show))
    return text


@dataclass(frozen=True)
class HostMemoryFloorRefusal:
    """What to tell an operator once no rerun can clear the refusal."""

    title: str
    detail: str
    fix: str


def host_memory_floor_refusal(exc, *, subject: str):
    """Render a residency refusal only when rerunning it would loop.

    Call this only from inside the offline fence. Every residency refusal
    raised before it is worth rerunning: entering the fence stops the daemon
    and re-probes, so the rerun measures a host the first attempt could not.
    Once that has happened there is nothing left for the same command to
    free, and repeating it returns the identical refusal -- so the operator
    is given the precondition instead. The rule decides this, not the
    measured shortfall. Unknown capacity keeps the one-row attempt and does
    not manufacture a host-memory refusal.
    """
    from daecore.inference.residency import (
        host_memory_shortfall_mb,
    )

    decision = getattr(exc, 'decision', None)
    if decision is None or decision.host_shortfall_mb is None:
        return None
    shortfall = host_memory_shortfall_mb(decision)
    detail = str(exc)
    if shortfall:
        detail = f'{detail} About {term.format_bytes(int(shortfall * (1 << 20)))} more must be free.'
    return HostMemoryFloorRefusal(
        title=f'{subject} cannot run on this host right now',
        detail=detail,
        fix='free host memory, then: daecore refresh',
    )
