"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass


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
        detail = f'{detail} About {shortfall:,.0f} MB more must be free.'
    return HostMemoryFloorRefusal(
        title=f'{subject} cannot run on this host right now',
        detail=detail,
        fix='free host memory, then: daecore refresh',
    )


def render_reference_refusal(exc: Exception, *, command: str) -> int:
    """Render one evidence-reference failure and return its exit code.

    Every verb that accepts a reference reports the same three outcomes the
    identity authority distinguishes -- ambiguous, wrong kind, unknown -- so
    the wording does not drift between the command that printed a reference
    and the command asked to accept it.
    """
    import sys

    from daecore import exit_codes, term
    from daecore.evidence_identity import AmbiguousEvidenceReference

    if isinstance(exc, AmbiguousEvidenceReference):
        term.step('fail', 'that reference names more than one item',
                  detail=str(exc), stream=sys.stderr)
        term.fix_hint(f'{command} <exact reference>', stream=sys.stderr)
    else:
        term.step('fail', 'that reference cannot be used here',
                  detail=str(exc), stream=sys.stderr)
    return exit_codes.FAILED
