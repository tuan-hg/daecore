"""The transition owner stops only the daemon it can prove it owns.

`activation.request_daemon_stop` signals a process only when the pidfile and
a live health response agree on one identity, and it refuses outright when
the runtime that would replace the daemon is older than the one serving —
whether the pidfile says so before any drain, or the daemon itself says so
when the versioned replacement request reaches it.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import paths
from daecore.daemon import activation, switching, update_state
from daecore.daemon.pidfile import PIDFILE_SCHEMA

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def _stop_with_pidfile(tmp_path, monkeypatch, content, *, health_owned=True,
                       health_pid=None, replacement_version=None,
                       drain='accepted'):
    """Call the owner's stop against one pidfile document; capture its seams."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    pidfile = paths.home() / 'daemon.pid'
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(content, encoding='utf-8')
    with mock.patch(
             'daecore.relay.tcp_alive', return_value=True,
         ), mock.patch(
             'daecore.daemon.process_control.daemon_health',
             return_value={
                 'pid': 4242 if health_pid is None else health_pid,
                 'version': '0.1.0',
                 'runtime_fingerprint': 'current',
                 'drain': {'state': 'running'},
             },
         ), mock.patch(
             'daecore.relay.health_identifies_daecore',
             return_value=health_owned,
         ) as health_claims, mock.patch(
             'daecore.daemon.process_control.request_replacement',
             return_value=drain,
         ) as replace, mock.patch(
             'daecore.daemon.process_control.terminate', return_value=True,
         ) as terminate, mock.patch(
             'daecore.daemon.process_control.wait_for_endpoint_down', return_value=True,
         ):
        try:
            result = activation.request_daemon_stop(
                replacement_version=replacement_version,
            )
        except RuntimeError as exc:
            result = exc
    return SimpleNamespace(
        result=result, pidfile=pidfile, terminate=terminate,
        health_claims=health_claims, replace=replace,
    )


_CURRENT = {
    'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': 4242,
    'host': '127.0.0.1', 'port': 7424,
}


def test_matching_pidfile_and_daecore_health_pid_is_terminated(
    tmp_path, monkeypatch,
):
    probe = _stop_with_pidfile(tmp_path, monkeypatch, json.dumps(_CURRENT))
    assert probe.result is True
    probe.terminate.assert_called_once_with(4242)
    assert not probe.pidfile.exists()
    probe.health_claims.assert_called_once_with(mock.ANY)
    assert probe.health_claims.call_args.args[0]['pid'] == 4242


@pytest.mark.parametrize('content', [
    '4244',
    json.dumps({'pid': 4242, 'host': '127.0.0.1', 'port': 7424}),
])
def test_a_pre_schema_pidfile_proves_no_ownership(tmp_path, monkeypatch, content):
    """A bare pid or a schema-less dict is no record: with the endpoint live,
    ownership cannot be proven and nothing is signalled."""
    probe = _stop_with_pidfile(tmp_path, monkeypatch, content)
    assert isinstance(probe.result, RuntimeError)
    assert 'ownership cannot be proven' in str(probe.result)
    probe.terminate.assert_not_called()
    probe.health_claims.assert_not_called()


def test_health_pid_must_match_the_pidfile(tmp_path, monkeypatch):
    raw = json.dumps(_CURRENT)
    probe = _stop_with_pidfile(tmp_path, monkeypatch, raw, health_pid=9999)
    assert isinstance(probe.result, RuntimeError)
    assert 'different processes' in str(probe.result)
    probe.terminate.assert_not_called()
    probe.health_claims.assert_called_once_with(mock.ANY)


def test_non_daecore_health_never_reaches_process_termination(tmp_path, monkeypatch):
    raw = json.dumps(_CURRENT)
    probe = _stop_with_pidfile(tmp_path, monkeypatch, raw, health_owned=False)
    assert isinstance(probe.result, RuntimeError)
    assert 'does not prove Daecore identity' in str(probe.result)
    probe.terminate.assert_not_called()
    probe.health_claims.assert_called_once_with(mock.ANY)


def test_unparseable_pidfile_returns_false(tmp_path, monkeypatch):
    probe = _stop_with_pidfile(tmp_path, monkeypatch, 'not a pidfile')
    assert isinstance(probe.result, RuntimeError)
    assert 'ownership cannot be proven' in str(probe.result)
    probe.terminate.assert_not_called()
    probe.health_claims.assert_not_called()


def test_absent_listener_with_no_pidfile_is_a_clean_noop(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    with mock.patch(
        'daecore.daemon.process_control.resolve_endpoint',
        return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    ), mock.patch(
        'daecore.relay.tcp_alive', return_value=False,
    ):
        assert activation.request_daemon_stop() is False


def test_recorded_daemon_version_refuses_a_downgrade_before_any_drain(
    tmp_path, monkeypatch,
):
    # The pidfile already names the serving release, so an older candidate is
    # refused while the daemon is still untouched — no drain is even asked
    # for, let alone a signal sent.
    raw = json.dumps({
        'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': 4242,
        'host': '127.0.0.1', 'port': 7424, 'version': '9.9.9',
    })
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, raw, replacement_version='9.9.8',
    )
    assert isinstance(probe.result, activation.DowngradeRefusedError)
    assert 'the running daemon is 9.9.9' in str(probe.result)
    probe.replace.assert_not_called()
    probe.terminate.assert_not_called()
    assert probe.pidfile.exists()


def test_unknown_diagnostic_version_defers_to_the_daemon_before_draining(
    tmp_path, monkeypatch,
):
    raw = json.dumps({
        'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': 4242,
        'host': '127.0.0.1', 'port': 7424, 'version': 'unknown',
    })
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, raw, replacement_version='1.2.3',
    )

    assert probe.result is True
    probe.replace.assert_called_once_with(
        '127.0.0.1', 7424, expected_pid=4242, target_version='1.2.3',
    )
    probe.terminate.assert_called_once_with(4242)


def test_daemon_refusal_of_the_candidate_stops_no_process(tmp_path, monkeypatch):
    # A pidfile with no recorded version cannot pre-judge the candidate, so
    # the daemon itself does: /admin/replace answers 409, the sender reads
    # 'refused', and the running process is left exactly as it was.
    raw = json.dumps(_CURRENT)
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, raw,
        replacement_version='9.9.8', drain='refused',
    )
    assert isinstance(probe.result, activation.DowngradeRefusedError)
    assert 'refused replacement' in str(probe.result)
    # The candidate identity is evidence the daemon judges, so it must ride
    # the request that reaches it.
    probe.replace.assert_called_once_with(
        '127.0.0.1', 7424, expected_pid=4242, target_version='9.9.8',
    )
    probe.terminate.assert_not_called()
    assert probe.pidfile.exists()


def test_unproven_identity_prevents_activation_from_stopping_a_process(tmp_path, monkeypatch):
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, json.dumps(_CURRENT), drain='unproven',
    )
    assert isinstance(probe.result, RuntimeError)
    assert 'could not be authenticated' in str(probe.result)
    probe.terminate.assert_not_called()
    assert probe.pidfile.exists()


def test_daemon_verification_requires_the_candidate_runtime_fingerprint(
    tmp_path, monkeypatch,
):
    candidate = tmp_path / 'runtime' / 'daecore-1.2.3'
    exe = candidate / 'Scripts' / 'daecore.exe'
    monkeypatch.setattr(
        'daecore.daemon.identity.runtime_fingerprint_for_install',
        lambda root: 'candidate-fingerprint',
    )
    monkeypatch.setattr(
        switching.subprocess,
        'run',
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                'alive': True,
                'health_error': None,
                'runtime_fingerprint': 'different-runtime',
                'execution_profile': {'active_profile': 'cpu.r3'},
            }),
        ),
    )

    assert switching.verify_activated_daemon(str(exe), 'cpu.r3') is False


def test_daemon_verification_reads_the_candidate_internal_snapshot(
    tmp_path, monkeypatch,
):
    candidate = tmp_path / 'runtime' / 'daecore-1.2.3'
    exe = candidate / 'Scripts' / 'daecore.exe'
    monkeypatch.setenv('PYTHONPATH', 'C:/wrong/source')
    monkeypatch.setenv('PYTHONHOME', 'C:/wrong/python')
    monkeypatch.setattr(
        'daecore.daemon.identity.runtime_fingerprint_for_install',
        lambda root: 'candidate-fingerprint',
    )
    run = mock.Mock(return_value=SimpleNamespace(
        returncode=0,
        stdout=json.dumps({
            'alive': True,
            'health_error': None,
            'drain_state': 'active',
            'runtime_fingerprint': 'candidate-fingerprint',
            'execution_profile': {'active_profile': 'cpu.r3'},
        }),
    ))
    monkeypatch.setattr(switching.subprocess, 'run', run)

    assert switching.verify_activated_daemon(str(exe), 'cpu.r3') is True

    command = run.call_args.args[0]
    assert command[0] == str(candidate / 'Scripts' / 'python.exe')
    assert command[1] == '-c'
    assert 'build_snapshot' in command[2]
    assert 'status --json' not in command[2]
    child_env = run.call_args.kwargs['env']
    assert 'PYTHONPATH' not in child_env
    assert 'PYTHONHOME' not in child_env


def test_offline_transition_refuses_an_older_candidate_before_staging(
    tmp_path, monkeypatch,
):
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    runtime_root = tmp_path / 'runtime'
    old = runtime_root / 'daecore-2.0.0'
    old.mkdir(parents=True)
    (runtime_root / 'current').write_text(str(old), encoding='utf-8')
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit',
        profile=profile.FLOOR_PROFILE, runtime_target=str(old),
        onnx_runtime_version='1.0.0', selection_reason='test',
        verification_detail='test',
    )
    monkeypatch.setattr(
        'daecore.daemon.identity.runtime_version_for_install', lambda _root: '2.0.0',
    )
    lease = mock.Mock()
    monkeypatch.setattr(
        'daecore.lifecycle_gate.acquire_lifecycle_lease',
        lambda *args, **kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    seams = activation.ActivationSeams(
        install=lambda **kwargs: pytest.fail('older candidate reached staging'),
    )
    request = activation.UpdateActivationRequest(
        target_version='1.0.0', candidate_version='1.0.0',
        requirement_version='1.0.0',
        runtime_root=runtime_root, requested_mode='cpu',
        requested_source='explicit',
        skip_models=True, restart_daemon=False, predecessor_exe=None,
        new_update_state=update_state.update_state_payload(update_state.UpdateState(
            source_kind='published', installed_version='1.0.0',
            runtime_target=str(runtime_root / 'daecore-1.0.0'),
            checked_at=1.0,
        )),
    )

    outcome = activation.run_update_transition(request, seams=seams)

    assert outcome.status == 'refused-downgrade'
    assert 'active runtime is 2.0.0' in outcome.detail
