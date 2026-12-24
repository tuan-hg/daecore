"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from daecore import term

if TYPE_CHECKING:
    from daecore.memory.action_preflight import MemoryActionRefusal


def forget_scope_label(scope: dict) -> str:
    kind = scope.get('kind')
    if kind == 'record':
        return f'memory {scope.get("reference", "")}'
    if kind == 'workspace':
        from daecore.workspace.project_links import UNKNOWN_PROJECT

        return f'workspace {scope.get("workspace_label") or UNKNOWN_PROJECT}'
    if kind == 'filter':
        return f'filtered owned memory · {scope["state"]} revisions'
    return 'ALL owned memory'


def project_link_prompt(original: str, target: str, reason: str) -> str:
    return f'Link {original} to {target} here ({reason})?'


def shown_error(error: BaseException | MemoryActionRefusal, *, machine: bool = False) -> str:
    """Explain reference refusals for people and show local times (exact for JSON)."""
    from daecore.evidence_identity import EvidenceIdentityError, MalformedEvidenceReference

    if not isinstance(error, BaseException):
        if error.reference_error is None or isinstance(error.reference_error, MalformedEvidenceReference):
            return error.message
        return term.reference_reason(error.reference_error, revert_hint=error.memory_hint)
    if isinstance(error, EvidenceIdentityError):
        return term.reference_reason(error)
    if isinstance(error.__cause__, EvidenceIdentityError):
        from daecore.memory.erasure_selection import ForgetError

        if isinstance(error, ForgetError):
            return term.reference_reason(error.__cause__)

    from daecore.memory.canonical.access_lock import shown_message
    from daecore.time_utils import calendar

    return shown_message(error, calendar().show if machine else term.format_when)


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
        title=f'{subject} cannot run on this computer now',
        detail=detail,
        fix='close other programs to free memory, then run `daecore refresh`',
    )
