"""Structured results emitted by repair precondition probes.

The assurance provider result is the authoritative health contract.  These
records carry bounded, structured facts for domain repair preconditions and
independent verification without parsing human text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# These statuses describe low-level probe observations. Public Doctor verdicts
# are derived from typed assurance provider results, not from this vocabulary.
ProbeStatus = Literal['OK', 'WARN', 'FAIL', 'SKIP', 'INFO', 'ACTIVATION']

@dataclass(frozen=True, slots=True)
class ProbeFinding:
    name: str
    status: ProbeStatus
    message: str
    payload: object | None = None
    # Optional full detail retained for machine or repair evidence.
    detail: str | None = None
    # Presentation-only workspace label. Never use it for repair routing.
    workspace: str | None = None
    # Opaque registry identity used for repair routing.
    workspace_id: str | None = None
__all__ = [
    'ProbeFinding',
    'ProbeStatus',
]
