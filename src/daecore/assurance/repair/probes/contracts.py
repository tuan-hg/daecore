"""Shared repair-probe contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROBE_STATUS_RANK: dict[str, int] = {
    'SKIP': 0,
    'OK': 1,
    'INFO': 2,
    'WARN': 3,
    'FAIL': 4,
    'ACTIVATION': 5,
}
"""One fail-closed severity order shared by every composite check."""


def probe_status_rank(status: str) -> int:
    """Return the canonical rank, rejecting an unknown status loudly."""
    try:
        return PROBE_STATUS_RANK[status]
    except KeyError as exc:
        raise ValueError(f'unknown repair-probe status: {status!r}') from exc


def manual_actions_from_payload(payload: Any) -> tuple[str, ...]:
    """Return normalized operator instructions declared by a probe payload."""
    if not isinstance(payload, dict):
        return ()
    declared = payload.get("manual_actions") or ()
    if isinstance(declared, str):
        declared = (declared,)
    return tuple(str(action).strip() for action in declared if str(action).strip())


@dataclass(frozen=True, slots=True)
class WorkspaceTarget:
    """One registry-resolved root inspected by a host repair probe.

    ``label`` is presentation-only. ``workspace_id`` is the routing identity;
    display names are neither unique nor authoritative.
    """

    root: Path
    label: str | None = None
    workspace_id: str | None = None
