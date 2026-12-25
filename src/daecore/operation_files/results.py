"""What work areas report: outcomes, previews and their one error."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Retention = Literal['resumable', 'retained', 'ready']


class WorkError(RuntimeError):
    """Work cannot prove its ownership or retention state."""


@dataclass(frozen=True)
class WorkResult:
    path: Path
    status: Literal['absent', 'retained', 'deferred', 'changed', 'removed', 'failed']
    reason: str
    bytes_removed: int = 0
    kind: str = 'artifact'
    entries_removed: int = 0


@dataclass(frozen=True)
class WorkRemoval:
    """A read-only preview bound to one group and its release decision."""

    path: Path
    reason: str
    identity: tuple[int, int, str]


__all__ = ['Retention', 'WorkError', 'WorkRemoval', 'WorkResult']
