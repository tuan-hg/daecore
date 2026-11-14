"""Serve publishes every admission disposition without changing CLI exit codes."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import daecore.cli.commands.serve as serve_command
import daecore.daemon_process.serve as daemon_serve
from daecore import exit_codes, lifecycle_gate
from daecore.daemon import automatic_recovery, spawn_guard, uninstall_transaction
from daecore.relay_support import environment, home_location, spawn_tracking
from tests._helpers.broken_stream import BrokenStream
from tests._helpers.handoffs import capture_handoffs


@pytest.fixture
def attempt(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    env = {}
    result = spawn_tracking.DaemonSpawnAttempt(env)
    with monkeypatch.context() as launch:
        launch.setattr(subprocess, 'Popen', lambda *_a, **_k: SimpleNamespace(pid=os.getpid(), poll=lambda: None))
        spawn_tracking.tracked_daemon_popen(['synthetic-daemon'], env=env)
    monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, env[spawn_tracking.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch)
    monkeypatch.setattr(uninstall_transaction, 'recover_uninstall_transaction', lambda: SimpleNamespace(spawn_allowed=True))
    monkeypatch.setattr(uninstall_transaction, 'completed_uninstall_allows_install_start', lambda *_a, **_k: False)
    monkeypatch.setattr(automatic_recovery, 'attempt_automatic_maintenance_recovery', lambda **_k: SimpleNamespace(state=None))
    monkeypatch.setattr(spawn_guard, 'maintenance_artifact_spawn_refusal', lambda: None)
    monkeypatch.setattr(spawn_guard, 'user_disabled_spawn_refusal', lambda: None)
    monkeypatch.setattr(spawn_guard, 'outdated_runtime_spawn_divergence', lambda: None)
    def render_refusal(_decision, *, bounded):
        assert bounded is True

    monkeypatch.setattr(spawn_guard, 'render_daemon_spawn_refusal', render_refusal)
    monkeypatch.setattr(lifecycle_gate, 'acquire_lifecycle_lease', lambda *_a, **_k: SimpleNamespace(
        lease=SimpleNamespace(release=Mock()),
    ))
    monkeypatch.setattr(daemon_serve, '_serve_with_lifecycle_lease', lambda *_a, **_k: pytest.fail('admission did not stop'))
    try:
        yield result
    finally:
        result.close()


@pytest.mark.parametrize('uninstalled', [True, False])
@pytest.mark.parametrize('stderr_state', ['open', 'closed', 'broken-pipe', 'missing'])
def test_uninstall_outcome_is_distinct_from_peer_startup(
    attempt, monkeypatch, uninstalled, capsys, stderr_state,
):
    status = uninstall_transaction.RecoveryStatus.UNINSTALLED if uninstalled else None
    monkeypatch.setattr(uninstall_transaction, 'recover_uninstall_transaction', lambda: SimpleNamespace(
        spawn_allowed=False, status=status, as_dict=lambda: {'spawn_allowed': False},
    ))
    with monkeypatch.context() as streams:
        if stderr_state != 'open':
            streams.setattr(sys, 'stderr', {
                'closed': BrokenStream(ValueError('closed stderr')),
                'broken-pipe': BrokenStream(BrokenPipeError('broken stderr')),
                'missing': None,
            }[stderr_state])
        code = serve_command.cmd_serve(SimpleNamespace())
    assert code == (exit_codes.OK if uninstalled else exit_codes.FAILED)
    assert attempt.outcome() == ('uninstalled' if uninstalled else 'maintenance')
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == ('{"spawn_allowed": false}\n' if stderr_state == 'open' else '')


@pytest.mark.parametrize('barrier', ['disabled', 'maintenance'])
def test_durable_barrier_publishes_its_own_outcome(attempt, monkeypatch, barrier):
    owner = 'user_disabled_spawn_refusal' if barrier == 'disabled' else 'maintenance_artifact_spawn_refusal'
    monkeypatch.setattr(spawn_guard, owner, lambda: SimpleNamespace())
    code = serve_command.cmd_serve(SimpleNamespace())
    assert code == (exit_codes.OK if barrier == 'disabled' else exit_codes.FAILED)
    assert attempt.outcome() == barrier


def _handoff_target(monkeypatch, tmp_path):
    from tests._helpers.runtime_targets import make_runtime_target

    target = make_runtime_target(home_location.daecore_home())
    (target.parent / 'current').write_text(str(target), encoding='utf-8')
    monkeypatch.setattr(spawn_guard, 'outdated_runtime_spawn_divergence', lambda: SimpleNamespace(
        running_fingerprint='old', current_fingerprint='new', current_target=target,
    ))
    return target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


@pytest.mark.parametrize('handed_off', [False, True])
@pytest.mark.parametrize('successor_outcome', ['disabled', 'uninstalled', 'maintenance', 'peer-startup', 'failed'])
def test_successor_outcome_survives_predecessor_exit(
    attempt, monkeypatch, tmp_path, handed_off, successor_outcome,
):
    _handoff_target(monkeypatch, tmp_path)

    dispatch = spawn_tracking.tracked_daemon_popen

    def start_successor(argv, **kwargs):
        assert attempt.outcome() == 'handed-off'
        assert kwargs['env'][spawn_tracking.SPAWN_OUTCOME_ENV] == str(attempt.path)
        process = dispatch(argv, **kwargs)
        if successor_outcome == 'failed':
            # A successor can fail before it classifies its own admission.
            spawn_tracking.report_spawn_failure(lambda: exit_codes.FAILED)()
        else:
            spawn_tracking.publish_spawn_outcome(successor_outcome)
        return process

    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: SimpleNamespace(poll=lambda: 1))
    monkeypatch.setattr(spawn_tracking, 'tracked_daemon_popen', start_successor)
    monkeypatch.setattr(spawn_guard, '_wait_for_successor_bind', lambda *_a: handed_off)
    code = serve_command.cmd_serve(SimpleNamespace())
    assert code == (exit_codes.OK if handed_off else exit_codes.FAILED)
    assert attempt.outcome() == successor_outcome
    assert spawn_tracking.SPAWN_OUTCOME_ENV not in os.environ
    assert environment.handoff_value(spawn_tracking.SPAWN_OUTCOME_ENV) is None
    spawn_tracking.publish_spawn_outcome("failed")
    assert attempt.outcome() == successor_outcome


@pytest.mark.parametrize('failure', ['missing-interpreter', 'creation-error', 'handoff-loop'])
def test_handoff_without_a_successor_records_failure(attempt, monkeypatch, tmp_path, failure):
    executable = _handoff_target(monkeypatch, tmp_path)
    if failure == 'missing-interpreter':
        executable.unlink()
    elif failure == 'handoff-loop':
        spawn_tracking.publish_spawn_outcome('handed-off')
        monkeypatch.setenv('DAECORE_SERVE_HANDOFF', '1')
        monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, str(attempt.path))
        capture_handoffs(monkeypatch)

    def no_child(*_a, **_k):
        assert failure == 'creation-error'
        raise OSError('creation failed')

    monkeypatch.setattr(subprocess, 'Popen', no_child)
    assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    assert attempt.outcome() == 'failed'


def test_unconfirmed_handoff_keeps_waiting_for_successor(attempt, monkeypatch, tmp_path):
    _handoff_target(monkeypatch, tmp_path)
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(spawn_guard, '_wait_for_successor_bind', lambda *_a: False)
    assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    assert attempt.outcome() == 'handed-off'
    assert spawn_tracking.spawn_wait_disposition(attempt) == 'wait'


@pytest.mark.parametrize('mode', [lifecycle_gate.LifecycleMode.STARTUP, lifecycle_gate.LifecycleMode.MAINTENANCE, None])
def test_live_lease_contention_is_a_wait_outcome(attempt, monkeypatch, mode):
    decision = lifecycle_gate.MaintenanceDecision(active=True, retryable=True, mode=mode)
    monkeypatch.setattr(lifecycle_gate, 'acquire_lifecycle_lease', lambda *_a, **_k: SimpleNamespace(lease=None, decision=decision))
    code = serve_command.cmd_serve(SimpleNamespace())
    assert code == (exit_codes.OK if mode is lifecycle_gate.LifecycleMode.STARTUP else exit_codes.FAILED)
    assert attempt.outcome() == ('peer-startup' if mode is lifecycle_gate.LifecycleMode.STARTUP else 'lifecycle-busy')


def test_barrier_appearing_under_startup_lease_records_maintenance(attempt, monkeypatch):
    barriers = iter([None, SimpleNamespace()])
    monkeypatch.setattr(spawn_guard, 'maintenance_artifact_spawn_refusal', lambda: next(barriers))
    assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    assert attempt.outcome() == 'maintenance'


@pytest.fixture
def port_handoff(attempt, monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_DAEMON_PORT', raising=False)
    monkeypatch.setattr(spawn_guard, 'outdated_runtime_spawn_divergence', lambda: SimpleNamespace(
        running_fingerprint='old', current_fingerprint='new', current_target=tmp_path / 'runtime',
    ))
    monkeypatch.setattr(
        lifecycle_gate, 'acquire_lifecycle_lease',
        lambda *_a, **_k: pytest.fail('handoff must settle before startup ownership'),
    )
    handoff = Mock(return_value=True)
    monkeypatch.setattr(spawn_guard, 'hand_off_serve_to_current', handoff)
    return handoff


@pytest.mark.parametrize('source', ['settings', 'argument', 'environment'])
def test_handoff_chooses_a_concrete_port_before_the_startup_lease(
    port_handoff, monkeypatch, tmp_path, source,
):
    from tests._authority_fixtures import write_authority

    port = 7431 if source == 'argument' else None
    if source == 'settings':
        write_authority(tmp_path, top_level='[setup.daemon]\nport = 7431')
    else:
        # An explicit port crosses the handoff even with unresolved settings.
        (tmp_path / 'memory').mkdir()
        monkeypatch.setattr(
            'daecore.daemon.trust.settings_daemon_port',
            lambda: pytest.fail('explicit handoff must not look up the settings port'),
        )
        monkeypatch.setenv('DAECORE_DAEMON_PORT', 'invalid' if source == 'argument' else '7431')

    assert serve_command.cmd_serve(SimpleNamespace(port=port)) == exit_codes.OK
    port_handoff.assert_called_once()
    assert port_handoff.call_args.kwargs['port'] == 7431


def test_handoff_refuses_an_unresolved_implicit_port(
    attempt, port_handoff, tmp_path, capsys,
):
    (tmp_path / 'memory').mkdir()

    assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    port_handoff.assert_not_called()
    assert attempt.outcome() == 'failed'
    assert 'could not load the configuration authority' in capsys.readouterr().err


@pytest.mark.parametrize('port', [None, 7431])
def test_retired_registry_stops_startup_with_a_terminal_outcome(attempt, tmp_path, monkeypatch, capsys, port):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'config.toml').write_bytes(b'registry_version = 3\n')
    monkeypatch.setattr(
        daemon_serve, 'run_daemon', lambda **_k: pytest.fail('retired registry must stop startup'),
    )

    assert serve_command.cmd_serve(SimpleNamespace(port=port)) == exit_codes.FAILED
    assert attempt.outcome() == 'failed'
    assert spawn_tracking.spawn_wait_disposition(attempt) == 'stop'
    assert capsys.readouterr().err.strip() == (
        f'rename {tmp_path / "config.toml"} to workspaces.toml with the daemon stopped'
    )


@pytest.mark.parametrize('failure', ['return', 'exception', 'system-exit', 'lease-error'])
def test_unclassified_early_failure_records_failed(attempt, monkeypatch, failure):
    def fail(*_a, **_k):
        if failure == 'exception':
            raise RuntimeError('startup failed')
        if failure == 'system-exit':
            raise SystemExit(exit_codes.USAGE)
        if failure == 'lease-error':
            raise OSError('lease unavailable')
        return exit_codes.FAILED

    if failure == 'lease-error':
        monkeypatch.setattr(lifecycle_gate, 'acquire_lifecycle_lease', fail)
    else:
        monkeypatch.setattr(daemon_serve, '_serve_with_lifecycle_lease', fail)
    if failure in {'exception', 'system-exit'}:
        with pytest.raises(RuntimeError if failure == 'exception' else SystemExit):
            serve_command.cmd_serve(SimpleNamespace())
    else:
        assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    assert attempt.outcome() == 'failed'


@pytest.mark.parametrize('valid', [False, True])
def test_install_authority_survives_only_a_validated_successor_handoff(
    port_handoff, monkeypatch, valid,
):
    value = 'synthetic-install-transaction'
    monkeypatch.setenv(uninstall_transaction.INSTALL_TRANSACTION_ENV_VAR, value)
    capture_handoffs(monkeypatch)
    monkeypatch.setattr(uninstall_transaction, 'completed_uninstall_allows_install_start',
                        lambda transaction_id, **_k: valid and transaction_id == value)
    assert serve_command.cmd_serve(SimpleNamespace(port=7431)) == exit_codes.OK
    assert port_handoff.call_args.kwargs['install_transaction_id'] == (value if valid else None)
    assert uninstall_transaction.INSTALL_TRANSACTION_ENV_VAR not in os.environ
    assert environment.handoff_value(uninstall_transaction.INSTALL_TRANSACTION_ENV_VAR) is None
