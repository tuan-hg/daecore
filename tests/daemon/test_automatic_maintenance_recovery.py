"""Automatic recovery acts only on one journal-proven maintenance owner."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.daemon.maintenance.automatic import (
    AutomaticRecoveryState,
    attempt_automatic_maintenance_recovery,
)


def _status(**overrides):
    values = {
        "active": True,
        "recovery_required": True,
        "integrity": "ok",
        "operation": "daecore.cli.store.restore",
        "detail": "the prior owner exited",
        "action": "Retry the same restore command.",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_no_barrier_returns_before_config_or_recovery(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.read_maintenance_status",
        lambda: _status(active=False),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic._recovery_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("an open installation needs no recovery config")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.NOT_NEEDED


def test_live_owner_is_never_adopted(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.read_maintenance_status",
        lambda: _status(recovery_required=False),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.recover_offline_maintenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("a live owner cannot be replaced")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.LIVE_OWNER
    assert result.operation == "daecore.cli.store.restore"


def test_invalid_evidence_stays_closed_with_the_owner_action(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.read_maintenance_status",
        lambda: _status(integrity="invalid"),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.BLOCKED
    assert result.action == "Retry the same restore command."


def test_exact_recovery_runs_once_and_reports_the_adjudicated_owner(monkeypatch) -> None:
    config = object()
    calls = []
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.read_maintenance_status",
        lambda: _status(),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic._recovery_config",
        lambda *_args, **_kwargs: config,
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.recover_offline_maintenance",
        lambda candidate, *, apply, restart_daemon: calls.append((candidate, apply, restart_daemon))
        or SimpleNamespace(
            operation_type="daecore.cli.store.restore",
            reason="the trusted checkpoint restores the predecessor",
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert calls == [(config, True, True)]
    assert result.state is AutomaticRecoveryState.RECOVERED
    assert result.operation == "daecore.cli.store.restore"
    assert "trusted checkpoint" in result.reason


def test_boot_update_recovery_defers_service_start_to_its_caller(monkeypatch):
    calls = []
    monkeypatch.setattr(
        'daecore.daemon.maintenance.automatic.read_maintenance_status', lambda: _status(),
    )
    monkeypatch.setattr(
        'daecore.daemon.maintenance.manifest.read_maintenance_manifest',
        lambda: SimpleNamespace(operation_journal_kind='runtime-update-v1', operation_type='update'),
    )
    monkeypatch.setattr(
        'daecore.daemon.update_transaction.recover_pending',
        lambda *, restart_service: calls.append(restart_service)
        or SimpleNamespace(status='committed', detail='verified'),
    )
    result = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert result.recovered
    assert calls == [False]


def test_failed_recovery_preserves_the_barrier_and_owner_action(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.read_maintenance_status",
        lambda: _status(),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic._recovery_config",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.automatic.recover_offline_maintenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("journal identity changed")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.BLOCKED
    assert result.reason == "RuntimeError: journal identity changed"
    assert result.action == "Retry the same restore command."
