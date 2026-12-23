"""Durable maintenance records and daemon stand-ins shared by the recovery tests."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from daecore import daemon_lock as daemon_locks
from daecore.daemon import fence as fence_module
from daecore.daemon.fence import DaemonStopResult
from daecore.daemon.maintenance import adjudication as adjudication_module
from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery
from daecore.daemon.maintenance.intent import begin_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.records import InstallationIdentity, MaintenancePhase
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.registry import policy_binding_for
from daecore.storage.index.schema import SCHEMA_VERSION

RESTORE_OPERATION = "daecore.cli.store.restore"
RESTORE_JOURNAL = "a" * 32


def maintenance_lease(operation: str = RESTORE_OPERATION):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def installation_identity(seed: str = "a") -> InstallationIdentity:
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version=str(SCHEMA_VERSION),
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at="2026-07-17T12:00:00Z",
    )


def crashed_fence(*, phase: MaintenancePhase = MaintenancePhase.FENCED,
                   operation: str = RESTORE_OPERATION, journal_kind: str = 'store-restore-v1'):
    lease = maintenance_lease(operation)
    intent = begin_maintenance_intent(lease=lease)
    manifest = begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind=journal_kind,
        operation_journal_id=RESTORE_JOURNAL,
        daemon_was_running=True,
        operation_binding=policy_binding_for(operation),
    )
    manifest = transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=MaintenancePhase.FENCED,
        installation_identity=installation_identity("a"),
    )
    if phase is MaintenancePhase.CUTOVER:
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.CUTOVER,
        )
    elif phase is MaintenancePhase.VERIFYING:
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.VERIFYING,
            installation_identity=installation_identity("b"),
        )
    lease.release()
    return intent, manifest


def provisional_entry(*, daemon_was_running: bool = True):
    """A dead owner's fence that never froze, which recovery aborts."""
    lease = maintenance_lease()
    intent = begin_maintenance_intent(lease=lease)
    begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-provisional",
        daemon_was_running=daemon_was_running,
        operation_binding=policy_binding_for(RESTORE_OPERATION),
    )
    lease.release()
    return intent


def isolate_recovery_io(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "already stopped"),
    )

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    monkeypatch.setattr(daemon_locks, "acquire_exclusive", lambda _path: daemon_lock())
    return events


def fake_current_identity(monkeypatch: pytest.MonkeyPatch, identity: InstallationIdentity) -> None:
    """Make ``identity`` the installation recovery finds, which no test machine can produce."""
    monkeypatch.setattr(adjudication_module, "capture_installation_identity", lambda _config: identity)


def fake_journal_inspection(monkeypatch: pytest.MonkeyPatch, inspect) -> None:
    """Replace what the owning operation proves from its journal."""
    monkeypatch.setattr(adjudication_module, "inspect_operation_recovery", inspect)


def decision_for(intent):
    """The decision recovery reaches from the records as they stand."""
    return adjudicate_maintenance_recovery(SimpleNamespace(), intent=intent)


def adjudicated(
    monkeypatch: pytest.MonkeyPatch,
    intent,
    *,
    seed: str = "a",
):
    fake_current_identity(monkeypatch, installation_identity(seed))
    return decision_for(intent)
