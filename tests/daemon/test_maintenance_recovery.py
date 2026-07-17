from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.lifecycle_gate import (
    LifecycleMode,
    acquire_lifecycle_lease,
    read_lifecycle_decision,
)
from daecore.daemon.maintenance import fence as fence_module
from daecore.daemon.maintenance import recovery as recovery_module
from daecore.daemon.maintenance.fence import DaemonStopResult, MaintenanceFenceError
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    read_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    InstallationIdentity,
    MaintenancePhase,
    RecoveryDisposition,
    begin_maintenance_manifest,
    read_maintenance_manifest,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.recovery import (
    adopt_offline_maintenance,
    clear_intent_only_maintenance,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
)


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    monkeypatch.setenv(
        "DAECORE_MEMORY_HOME",
        str(tmp_path / "memory-home" / "projects"),
    )
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


def _lease(operation: str = "store restore"):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def _identity(seed: str = "a") -> InstallationIdentity:
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version="8",
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version="13.1",
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at="2026-07-17T12:00:00Z",
    )


def _verification(seed: str = "b") -> MaintenanceVerification:
    identity = _identity(seed)
    return MaintenanceVerification(
        selected_identity=identity,
        selected_identity_sha256=installation_identity_sha256(identity),
        operation_verification_sha256="e" * 64,
        convergence_drift=(),
        verification_sha256="f" * 64,
    )


def _crashed_fence(*, phase: MaintenancePhase = MaintenancePhase.FENCED):
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    manifest = begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-1",
        daemon_was_running=True,
    )
    manifest = transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=MaintenancePhase.FENCED,
        installation_identity=_identity("a"),
    )
    if phase is MaintenancePhase.VERIFYING:
        manifest = transition_maintenance_manifest(
            lease=lease,
            expected_manifest_hash=manifest.manifest_hash,
            target_phase=MaintenancePhase.VERIFYING,
            installation_identity=_identity("b"),
        )
    lease.release()
    return intent, manifest


def _isolate_recovery_io(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        recovery_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "already stopped"),
    )

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    monkeypatch.setattr(recovery_module, "_daemon_lock_context", daemon_lock)
    return events


def test_recovery_adopts_exact_journal_and_holds_outer_controls(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    events = _isolate_recovery_io(monkeypatch)

    handle = adopt_offline_maintenance(
        SimpleNamespace(),
        operation="store restore",
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
        operation_journal_kind=original.operation_journal_kind,
        operation_journal_id=original.operation_journal_id,
        disposition=RecoveryDisposition.ROLL_BACK,
        resume_phase=MaintenancePhase.ROLLBACK,
        evidence_sha256="d" * 64,
    )
    try:
        assert events == ["lock-enter"]
        assert read_lifecycle_decision().active is True
        assert handle.manifest.phase is MaintenancePhase.RECOVERY_REQUIRED
        assert handle.manifest.original_owner_pid == original.original_owner_pid
        assert handle.manifest.recovery_lineage[-1].prior_phase is MaintenancePhase.FENCED
        assert handle.daemon_was_running is True
    finally:
        handle.defer_to_recovery()

    assert events[-1] == "lock-exit"
    assert read_lifecycle_decision().active is False


def test_recovery_resumes_only_adopted_phase(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    _isolate_recovery_io(monkeypatch)
    handle = adopt_offline_maintenance(
        SimpleNamespace(),
        operation="store restore",
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
        operation_journal_kind=original.operation_journal_kind,
        operation_journal_id=original.operation_journal_id,
        disposition=RecoveryDisposition.ROLL_BACK,
        resume_phase=MaintenancePhase.ROLLBACK,
        evidence_sha256="d" * 64,
    )
    try:
        resumed = handle.resume_recovery()
        assert resumed.phase is MaintenancePhase.ROLLBACK
    finally:
        handle.defer_to_recovery()


def test_recovered_reopening_reverifies_then_restores_original_service(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence(phase=MaintenancePhase.VERIFYING)
    _isolate_recovery_io(monkeypatch)
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )
    restarted: list[bool] = []
    monkeypatch.setattr(
        fence_module,
        "_restart_daemon",
        lambda: restarted.append(True) or True,
    )
    handle = adopt_offline_maintenance(
        SimpleNamespace(),
        operation="store restore",
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
        operation_journal_kind=original.operation_journal_kind,
        operation_journal_id=original.operation_journal_id,
        disposition=RecoveryDisposition.ROLL_FORWARD,
        resume_phase=MaintenancePhase.REOPENING,
        evidence_sha256="d" * 64,
    )

    resumed = handle.resume_recovery(
        expected_identity_sha256=installation_identity_sha256(_identity("b")),
        operation_verification_sha256="e" * 64,
    )
    assert resumed.phase is MaintenancePhase.REOPENING
    handle.reopen()

    assert restarted == [True]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_recovery_mismatch_releases_process_controls_without_rewrite(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, original = _crashed_fence()
    before = read_maintenance_manifest()
    events = _isolate_recovery_io(monkeypatch)

    with pytest.raises(MaintenanceFenceError, match="journal"):
        adopt_offline_maintenance(
            SimpleNamespace(),
            operation="store restore",
            expected_intent_hash=intent.intent_hash,
            expected_correlation_id=intent.correlation_id,
            operation_journal_kind="wrong-journal",
            operation_journal_id=original.operation_journal_id,
            disposition=RecoveryDisposition.ROLL_BACK,
            resume_phase=MaintenancePhase.ROLLBACK,
            evidence_sha256="d" * 64,
        )

    assert events == ["lock-enter", "lock-exit"]
    assert read_lifecycle_decision().active is False
    assert read_maintenance_manifest() == before


def test_intent_only_recovery_clears_exact_pre_manifest_barrier(
    isolated_control: None,
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    lease.release()

    assert clear_intent_only_maintenance(
        operation="store restore",
        expected_intent_hash=intent.intent_hash,
        expected_correlation_id=intent.correlation_id,
    ) is True

    assert read_maintenance_intent() is None
    assert read_lifecycle_decision().active is False
