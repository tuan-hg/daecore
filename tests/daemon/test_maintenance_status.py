from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance import status as status_module
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
    maintenance_manifest_path,
)
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.operations.registry import policy_binding_for

_RESTORE_OPERATION = "daecore.cli.store.restore"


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


def _lease(operation: str = _RESTORE_OPERATION):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert attempt.lease is not None
    return attempt.lease


def test_open_installation_has_inactive_status(isolated_control: None) -> None:
    status = read_maintenance_status()

    assert status.active is False
    assert status.integrity == "ok"
    assert status.phase == "open"


def test_intent_and_manifest_report_operation_phase_and_age(
    isolated_control: None,
) -> None:
    lease = _lease()
    try:
        intent = begin_maintenance_intent(lease=lease)
        begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind="store-restore",
            operation_journal_id="restore-1",
            daemon_was_running=False,
            operation_binding=policy_binding_for(_RESTORE_OPERATION),
        )
        status = read_maintenance_status()
    finally:
        lease.release()

    assert status.active is True
    assert status.integrity == "ok"
    assert status.operation == _RESTORE_OPERATION
    assert status.posture == "offline"
    assert status.phase == "entering"
    assert status.recovery_required is False
    assert status.age_seconds is not None
    assert status.age_seconds >= 0


def test_dead_manifest_owner_requires_recovery_without_rewriting_phase(
    isolated_control: None,
) -> None:
    lease = _lease()
    intent = begin_maintenance_intent(lease=lease)
    begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-dead-owner",
        daemon_was_running=True,
        operation_binding=policy_binding_for(_RESTORE_OPERATION),
    )
    lease.release()

    status = read_maintenance_status()

    assert status.phase == "entering"
    assert status.recovery_required is True
    assert "owner exited" in (status.detail or "")


def test_dead_intent_only_owner_requires_recovery(
    isolated_control: None,
) -> None:
    lease = _lease()
    begin_maintenance_intent(lease=lease)
    lease.release()

    status = read_maintenance_status()

    assert status.phase == "entering"
    assert status.recovery_required is True
    assert "before publishing" in (status.detail or "")


def test_same_process_with_wrong_correlation_is_not_the_live_owner(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = _lease()
    try:
        intent = begin_maintenance_intent(lease=lease)
        begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind="store-restore",
            operation_journal_id="restore-correlation",
            daemon_was_running=False,
            operation_binding=policy_binding_for(_RESTORE_OPERATION),
        )
        live = status_module.read_lifecycle_decision()
        monkeypatch.setattr(
            status_module,
            "read_lifecycle_decision",
            lambda: type(live)(
                active=live.active,
                mode=live.mode,
                operation=live.operation,
                retryable=live.retryable,
                owner_pid=live.owner_pid,
                owner_start_identity=live.owner_start_identity,
                correlation_id="f" * 32,
                reason=live.reason,
            ),
        )

        status = read_maintenance_status()
    finally:
        lease.release()

    assert status.recovery_required is True
    assert "owner exited" in (status.detail or "")


def test_corrupt_intent_is_visible_and_never_rewritten(
    isolated_control: None,
) -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not-json")

    status = read_maintenance_status()

    assert status.active is True
    assert status.integrity == "invalid"
    assert "intent" in (status.detail or "")
    assert path.read_bytes() == b"{not-json"


def test_orphan_manifest_is_integrity_failure(isolated_control: None) -> None:
    lease = _lease()
    try:
        intent = begin_maintenance_intent(lease=lease)
        begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind="store-restore",
            operation_journal_id="restore-2",
            daemon_was_running=False,
            operation_binding=policy_binding_for(_RESTORE_OPERATION),
        )
    finally:
        lease.release()
    maintenance_intent_path().unlink()

    status = read_maintenance_status()

    assert status.active is True
    assert status.integrity == "invalid"
    assert status.phase == "unknown"
    assert maintenance_manifest_path().exists()
