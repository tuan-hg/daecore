"""Shared remediation primitives used by more than one domain module."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class SafetyTier(Enum):
    """How aggressively ``--fix`` may resolve a finding."""

    AUTO = 'auto'
    PROMPT = 'prompt'
    INTERACTIVE = 'interactive'
    UNFIXABLE = 'unfixable'


@dataclass
class RemediationContext:
    """Inputs every remediation callable receives.

    Kept as a struct so the registry stays a plain ``dict[name, fn]``
    without leaking call-site shape into every entry's signature.
    """

    project_root: Path
    yes: bool = False
    dry_run: bool = False
    config: object | None = None


@dataclass
class RemediationOutcome:
    """Result of running a single remediation."""

    status: str  # 'fixed' | 'skipped' | 'prompt-required' | 'sidecar' | 'error' | 'noop'
    detail: str = ''


# Type alias for a remediation function — uniform shape per registry entry.
RemediationFn = Callable[[RemediationContext], RemediationOutcome]


@dataclass(frozen=True)
class RemediationEntry:
    """One check's classification + the callable that resolves it."""

    tier: SafetyTier
    fn: RemediationFn | None = None
    description: str = ''


def _remediate_unfixable(ctx: RemediationContext) -> RemediationOutcome:
    """Stub for findings that --fix cannot resolve on its own."""
    return RemediationOutcome(
        status='skipped',
        detail='finding requires operator action; --fix cannot resolve',
    )
