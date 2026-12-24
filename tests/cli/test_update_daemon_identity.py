"""The transition owner stops only the daemon it can prove it owns.

`activation.request_daemon_stop` signals a process only when the pidfile and
a live health response agree on one identity, and it refuses outright when
the runtime that would replace the daemon is older than the one serving —
whether the pidfile says so before any drain, or the daemon itself says so
when the versioned replacement request reaches it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import paths
from daecore.daemon import activation, runtime_switch
from daecore.daemon.pidfile import PIDFILE_SCHEMA
from daecore.daemon.update import ownership as update_ownership
from daecore.daemon.update import state as update_state
from daecore.relay_support import processes
from tests._helpers.runtime_targets import entry_python

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def _stop_with_pidfile(tmp_path, monkeypatch, content, *, health_owned=True,
                       health_pid=None,
                       drain='accepted'):
    """Call the owner's stop against one pidfile document; capture its seams."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    pidfile = paths.home() / 'daemon.pid'
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(content, encoding='utf-8')
    with mock.patch(
             'daecore.relay_support.identity.tcp_alive', return_value=True,
         ), mock.patch(
             'daecore.daemon.trust.daemon_health',
             return_value={
                 'pid': 4242 if health_pid is None else health_pid,
                 'version': '0.1.0',
                 'runtime_fingerprint': 'current',
                 'drain': {'state': 'running'},
             },
         ), mock.patch(
             'daecore.relay_support.identity.health_identifies_daecore',
             return_value=health_owned,
         ) as health_claims, mock.patch(
             'daecore.daemon.replacement.request_replacement',
             return_value=drain,
         ) as replace, mock.patch(
             'daecore.daemon.replacement.terminate', return_value=True,
         ) as terminate, mock.patch(
             'daecore.daemon.replacement.wait_for_endpoint_down', return_value=True,
         ):
        try:
            result = activation.request_daemon_stop()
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
    start = processes.process_start_token(os.getpid())
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, json.dumps({**_CURRENT, 'process_start_token': start}),
    )
    assert probe.result is True
    probe.terminate.assert_called_once_with(4242, start)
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
        'daecore.daemon.trust.resolve_endpoint',
        return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    ), mock.patch(
        'daecore.relay_support.identity.tcp_alive', return_value=False,
    ):
        assert activation.request_daemon_stop() is False


def test_a_refused_replacement_stops_no_process(tmp_path, monkeypatch):
    probe = _stop_with_pidfile(
        tmp_path, monkeypatch, json.dumps(_CURRENT), drain='refused',
    )
    assert isinstance(probe.result, RuntimeError)
    assert 'refused replacement' in str(probe.result)
    probe.replace.assert_called_once_with('127.0.0.1', 7424, expected_pid=4242)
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
        runtime_switch.subprocess,
        'run',
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                'alive': True,
                'health_error': None,
                'runtime_fingerprint': 'different-runtime',
                'execution_profile': {'active_profile': 'cpu.r4'},
            }),
        ),
    )

    assert runtime_switch.verify_activated_daemon(str(exe), 'cpu.r4') is False


def test_daemon_verification_reads_the_candidate_internal_snapshot(
    tmp_path, monkeypatch,
):
    candidate = tmp_path / 'runtime' / 'daecore-1.2.3'
    exe = Path(entry_python(candidate)).with_name('daecore.exe' if os.name == 'nt' else 'daecore')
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
            'execution_profile': {'active_profile': 'cpu.r4'},
        }),
    ))
    monkeypatch.setattr(runtime_switch.subprocess, 'run', run)

    assert runtime_switch.verify_activated_daemon(str(exe), 'cpu.r4') is True

    command = run.call_args.args[0]
    assert command == [entry_python(candidate), '-I', '-m', 'daecore.entry', 'status-snapshot']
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
        restart_daemon=False, predecessor_exe=None,
        new_update_state=update_state.update_state_payload(update_state.UpdateState(
            source_kind='published', installed_version='1.0.0',
            runtime_target=str(runtime_root / 'daecore-1.0.0'),
            checked_at=1.0,
        )),
    )

    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    try:
        outcome = activation.run_update_transition(request, seams=seams, update_lock=lock)
    finally:
        lock.release()

    assert outcome.status == 'refused-downgrade'
    assert outcome.detail == '1.0.0 is older than the installed 2.0.0'
