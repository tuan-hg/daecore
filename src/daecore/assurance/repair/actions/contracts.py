"""Small result shapes shared by domain repair actions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RemediationOutcome:
    """Result of running a single feature-owned repair action."""

    status: str  # 'fixed' | 'skipped' | 'error'
    detail: str = ''
