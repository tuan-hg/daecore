"""Small result shapes shared by domain repair actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RemediationContext:
    """Inputs every feature-owned repair action receives.

    A single immutable call shape keeps recipe adapters independent from CLI
    and daemon invocation details.
    """

    project_root: Path
    yes: bool = False
    dry_run: bool = False
    config: object | None = None


@dataclass(frozen=True, slots=True)
class RemediationOutcome:
    """Result of running a single feature-owned repair action."""

    status: str  # 'fixed' | 'skipped' | 'prompt-required' | 'sidecar' | 'error' | 'noop'
    detail: str = ''
