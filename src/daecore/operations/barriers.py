"""The installation barriers admission reads, without importing the daemon package that keeps them.

Durable maintenance records and an interrupted uninstall stop new work. The daemon package, which sits above
operations, keeps and reads them: each process installs its reader once at startup, and admission asks it
whenever an operation must respect those barriers. Admission refuses such an operation in a process that
installed no reader, so a process that skipped the installation cannot run unguarded work.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from daecore.lifecycle_gate import MaintenanceDecision


class MaintenanceState(Protocol):
    """The maintenance records as admission reads them."""

    active: bool
    integrity: str
    recovery_required: bool
    action: str | None


class MaintenanceIntentRecord(Protocol):
    """The durable intent a maintenance operation publishes before it starts."""

    operation: str
    correlation_id: str
    intent_hash: str


class MaintenanceManifestRecord(Protocol):
    """The manifest a maintenance operation binds to its intent once it has frozen the installation."""

    operation_type: str
    intent_correlation_id: str
    intent_hash: str


class InstallationBarriers(Protocol):
    """What admission asks about the installation before work starts."""

    def fence(self) -> MaintenanceDecision | None:
        """The fence the durable maintenance records raise, or None when they raise none."""

    def maintenance_status(self) -> MaintenanceState:
        """The maintenance records now."""

    def interrupted_uninstall(self) -> str | None:
        """Why an interrupted uninstall must converge first ('' when it gives no reason), or None when none must."""

    def recover_maintenance(self, *, wait_for_update_recovery: bool) -> str | None:
        """Run the bounded automatic recovery of abandoned maintenance: why it stopped when it is blocked, else None."""

    def recovery_records(self) -> tuple[MaintenanceIntentRecord | None, MaintenanceManifestRecord | None]:
        """The durable maintenance intent and manifest, each None when absent."""


_installed: InstallationBarriers | None = None


def install(barriers: InstallationBarriers) -> None:
    """Install this process's reader; every process entry does so once at startup."""
    global _installed
    _installed = barriers


def installed() -> InstallationBarriers | None:
    """The reader this process installed, or None."""
    return _installed


__all__ = [
    'InstallationBarriers',
    'MaintenanceIntentRecord',
    'MaintenanceManifestRecord',
    'MaintenanceState',
    'install',
    'installed',
]
