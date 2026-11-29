"""Automatic recovery acts only on one journal-proven maintenance owner."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.config import ResourcesConfig
from daecore.daemon.automatic_recovery import (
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
        "daecore.daemon.automatic_recovery.read_maintenance_status",
        lambda: _status(active=False),
    )
    monkeypatch.setattr(
        "daecore.config.load_daemon_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("an open installation needs no recovery config")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.NOT_NEEDED


def test_live_owner_is_never_adopted(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.read_maintenance_status",
        lambda: _status(recovery_required=False),
    )
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.recover_offline_maintenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("a live owner cannot be replaced")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.LIVE_OWNER
    assert result.operation == "daecore.cli.store.restore"


def test_invalid_evidence_stays_closed_with_the_owner_action(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.read_maintenance_status",
        lambda: _status(integrity="invalid"),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.BLOCKED
    assert result.action == "Retry the same restore command."


def test_exact_recovery_runs_once_and_reports_the_adjudicated_owner(monkeypatch) -> None:
    config = SimpleNamespace(resources=ResourcesConfig())
    calls = []
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.read_maintenance_status",
        lambda: _status(),
    )
    monkeypatch.setattr(
        "daecore.config.load_daemon_config",
        lambda *_args, **_kwargs: config,
    )
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.recover_offline_maintenance",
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


@pytest.mark.parametrize('chosen', [False, True])
def test_the_home_a_recovery_binds_is_released_when_it_ends(tmp_path, monkeypatch, chosen):
    """A recovery binds this process to the home it reopens; afterwards the caller finds its home as before.

    Otherwise a later command in the same process would see the variable as one a person set,
    and any service it started would inherit a home that outranks the recorded location.
    """
    import os

    before = str(tmp_path / 'chosen-home') if chosen else None
    if before is None:
        monkeypatch.delenv('DAECORE_HOME', raising=False)
    else:
        monkeypatch.setenv('DAECORE_HOME', before)
    recovered = str(tmp_path / 'recovered-home')
    monkeypatch.setattr('daecore.daemon.automatic_recovery.read_maintenance_status', lambda: _status())
    monkeypatch.setattr('daecore.daemon.maintenance.manifest.read_maintenance_manifest', lambda: SimpleNamespace(
        operation_type='daecore.cli.store.relocate.apply', operation_journal_kind='home-relocation-v2',
        operation_journal_id='0' * 32))

    def binding_config(*, operation_type, journal_kind, journal_id):
        # As the home-move adapter does, so its diagnostics never land in a folder being set aside.
        os.environ['DAECORE_HOME'] = recovered
        return SimpleNamespace()

    monkeypatch.setattr('daecore.operations.recovery.operation_recovery_config', binding_config)
    seen = []
    monkeypatch.setattr(
        'daecore.daemon.automatic_recovery.recover_offline_maintenance',
        lambda _config, *, apply, restart_daemon: seen.append(os.environ['DAECORE_HOME'])
        or SimpleNamespace(operation_type='daecore.cli.store.relocate.apply', reason='rolled back'),
    )

    assert attempt_automatic_maintenance_recovery().recovered
    assert seen == [recovered]
    assert os.environ.get('DAECORE_HOME') == before


def test_boot_update_recovery_defers_service_start_to_its_caller(monkeypatch):
    calls = []
    monkeypatch.setattr(
        'daecore.daemon.automatic_recovery.read_maintenance_status', lambda: _status(),
    )
    monkeypatch.setattr(
        'daecore.daemon.maintenance.manifest.read_maintenance_manifest',
        lambda: SimpleNamespace(operation_journal_kind='runtime-update-v1', operation_type='update'),
    )
    monkeypatch.setattr(
        'daecore.daemon.update.dispatch.recover_pending',
        lambda *, restart_service: calls.append(restart_service)
        or SimpleNamespace(status='committed', detail='verified'),
    )
    result = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert result.recovered
    assert calls == [False]


@pytest.mark.parametrize('pending', [False, True])
def test_an_update_recovery_closed_unchanged_counts_as_recovered(tmp_path, monkeypatch, pending):
    """A closed update leaves nothing to recover, so its failed result is news, not a blocked barrier."""
    from daecore.daemon.update import journal as update_journal

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    if pending:
        update_journal.active_path().write_text('{}', encoding='utf-8')
    monkeypatch.setattr('daecore.daemon.automatic_recovery.read_maintenance_status', lambda: _status())
    monkeypatch.setattr(
        'daecore.daemon.maintenance.manifest.read_maintenance_manifest',
        lambda: SimpleNamespace(operation_journal_kind='runtime-update-v1', operation_type='update'),
    )
    detail = 'the interrupted update was undone before it changed anything: the pause failed'
    monkeypatch.setattr('daecore.daemon.update.dispatch.recover_pending',
                        lambda *, restart_service: SimpleNamespace(status='failed', detail=detail))
    result = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert result.state is (AutomaticRecoveryState.BLOCKED if pending else AutomaticRecoveryState.RECOVERED)
    assert result.reason == detail


@pytest.mark.parametrize('running', [False, True])
def test_model_recovery_pins_accepted_settings_or_reuses_the_running_daemon(tmp_path, monkeypatch, running):
    from daecore.config import load_config, pin_daemon_config
    from daecore.inference.memory_budget import gpu_reserve_mb, pin_gpu_reserve_mb

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')
    settings = tmp_path / 'daecore.toml'
    settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 3\n')
    if running:
        pin_daemon_config(load_config())
        pin_gpu_reserve_mb(3)
    settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 7\n')
    expected = 3 if running else 7
    monkeypatch.setattr('daecore.daemon.automatic_recovery.read_maintenance_status', lambda: _status())
    monkeypatch.setattr('daecore.daemon.maintenance.manifest.read_maintenance_manifest', lambda: None)

    def recover(config, **_kwargs):
        assert gpu_reserve_mb() == config.resources.gpu_reserve_mb == expected
        settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 11\n')
        return SimpleNamespace(operation_type='daecore.cli.refresh', reason='verified')

    monkeypatch.setattr('daecore.daemon.automatic_recovery.recover_offline_maintenance', recover)
    assert attempt_automatic_maintenance_recovery().recovered
    assert gpu_reserve_mb() == expected
    with pytest.raises(RuntimeError, match='resources.gpu_reserve_mb changed after startup'):
        pin_gpu_reserve_mb(load_config().resources.gpu_reserve_mb)
    assert gpu_reserve_mb() == expected


def test_special_relocation_recovery_does_not_need_resource_settings(monkeypatch):
    special = object()
    monkeypatch.setattr('daecore.daemon.automatic_recovery.read_maintenance_status', lambda: _status())
    monkeypatch.setattr('daecore.daemon.maintenance.manifest.read_maintenance_manifest', lambda: SimpleNamespace(
        operation_type='relocate', operation_journal_kind='relocation', operation_journal_id='example',
    ))
    monkeypatch.setattr('daecore.operations.recovery.operation_recovery_config', lambda **_kwargs: special)
    monkeypatch.setattr('daecore.config.load_daemon_config', lambda: pytest.fail('relocation needs its journal config'))

    def recover(config, **_kwargs):
        assert config is special
        return SimpleNamespace(operation_type='relocate', reason='verified')

    monkeypatch.setattr('daecore.daemon.automatic_recovery.recover_offline_maintenance', recover)
    assert attempt_automatic_maintenance_recovery().recovered


def test_failed_recovery_preserves_the_barrier_and_owner_action(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.read_maintenance_status",
        lambda: _status(),
    )
    monkeypatch.setattr(
        "daecore.config.load_daemon_config",
        lambda *_args, **_kwargs: SimpleNamespace(resources=ResourcesConfig()),
    )
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.recover_offline_maintenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("journal identity changed")
        ),
    )

    result = attempt_automatic_maintenance_recovery()

    assert result.state is AutomaticRecoveryState.BLOCKED
    assert result.reason == "journal identity changed"
    assert result.action == "Retry the same restore command."
