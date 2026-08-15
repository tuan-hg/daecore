"""Canonical-state recovery checkpoints."""
from __future__ import annotations

from . import engine
from .contracts import (
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointRestoreResult,
    CheckpointResult,
    CheckpointTrigger,
    ScratchVerification,
)
from .engine import CanonicalCheckpointEngine
from .provider import RecoveryCheckpointProvider
from .verify import reap_stale_checkpoint_scratch, verify_checkpoint

__all__ = [
    "CanonicalCheckpointEngine",
    "CheckpointError",
    "CheckpointInventoryEntry",
    "CheckpointRestoreResult",
    "CheckpointResult",
    "CheckpointTrigger",
    "RecoveryCheckpointProvider",
    "ScratchVerification",
    "engine",
    "reap_stale_checkpoint_scratch",
    "verify_checkpoint",
]
