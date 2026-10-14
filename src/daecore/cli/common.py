"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import term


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
