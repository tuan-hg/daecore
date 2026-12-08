"""Frozen uninstall intent and structured notices and outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.security.key_material import KeyDeletionPlan
    from daecore.setup.uninstall import UninstallItem


@dataclass(frozen=True)
class ApprovedUninstallPlan:
    items: tuple[UninstallItem, ...]
    dry_run: bool
    purge: bool
    system_home: Path
    frozen_record_count: int | None = None
    frozen_manifest_version: str | None = None
    frozen_manifest_created_at: str | None = None
    frozen_key_plan: KeyDeletionPlan | None = None
    frozen_store_targets: tuple[Path, ...] = ()


@dataclass(frozen=True)
class UninstallNotice:
    level: str
    label: str
    detail: str
    error_stream: bool = False
    persistent: bool = False
    fix: str | None = None


@dataclass(frozen=True)
class UninstallResult:
    success: bool
    detail: str
    refusal: dict | None = None
    # The runtime stayed for the waiting launcher, which removes it only after a success.
    runtime_left: bool = False
