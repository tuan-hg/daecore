"""Process-identity safety for daemon pidfile repair."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest

from daecore.assurance.repair.actions.contracts import RemediationContext
from daecore.assurance.repair.actions.daemon import (
    StaleDaemonPidUnavailable,
    _current_stale_daemon_pid,
    _remediate_daemon_pidfile,
)
from daecore.assurance.repair.probes.daemon import (
    _daemon_pidfile_finding,
    _DaemonSnapshot,
)


def _ctx(home: Path) -> RemediationContext:
    return RemediationContext(project_root=home, dry_run=False, yes=False)


def _health(pid: int) -> dict:
    return {
        'pid': pid,
        'version': 'test',
        'drain': {},
        'started_at': 1.0,
        'runtime_fingerprint': 'fp',
    }


def test_stops_the_proven_daemon_instead_of_writing_a_tokenless_pidfile(tmp_path):
    pidfile = tmp_path / 'daemon.pid'
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             side_effect=[True, True, False],
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=99999,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value=_health(99999),
         ), mock.patch(
             'daecore.scripts.mcp_launcher._request_daemon_replace',
             return_value='accepted',
         ) as replace, mock.patch(
             'daecore.scripts.mcp_launcher._launcher_package_version',
             return_value='4.5.6',
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._terminate_pid',
         ) as terminate, mock.patch(
             'daecore.paths.home', return_value=tmp_path,
         ), mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
        outcome = _remediate_daemon_pidfile(_ctx(tmp_path))

    assert outcome.status == 'fixed'
    assert not pidfile.exists()
    # The candidate this repair would leave behind is its own runtime, so the
    # daemon receives that version as the evidence it verifies.
    replace.assert_called_once_with('127.0.0.1', 7424, target_version='4.5.6')
    terminate.assert_called_once_with(99999)


def test_a_newer_daemon_refuses_replacement_and_is_left_running(tmp_path):
    """A refusal proves the live daemon is ahead of this repair's own runtime.

    Terminating it would downgrade the service, so the repair reports the
    convergence the operator owns instead of signalling the process.
    """
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             return_value=True,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=1234,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value=_health(1234),
         ), mock.patch(
             'daecore.scripts.mcp_launcher._request_daemon_replace',
             return_value='refused',
         ), mock.patch(
             'daecore.scripts.mcp_launcher._launcher_package_version',
             return_value='1.0.0',
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._terminate_pid',
         ) as terminate, mock.patch(
             'daecore.paths.home', return_value=tmp_path,
         ), mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
        outcome = _remediate_daemon_pidfile(_ctx(tmp_path))

    assert outcome.status == 'error'
    assert 'newer than the active runtime' in outcome.detail
    assert 'daecore update' in outcome.detail
    terminate.assert_not_called()


def test_an_unversioned_repair_never_terminates_the_daemon(tmp_path):
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             return_value=True,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=1234,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value=_health(1234),
         ), mock.patch(
             'daecore.scripts.mcp_launcher._launcher_package_version',
             return_value=None,
         ), mock.patch(
             'daecore.scripts.mcp_launcher._request_daemon_replace',
         ) as replace, mock.patch(
             'daecore.assurance.repair.actions.daemon._terminate_pid',
         ) as terminate, mock.patch(
             'daecore.paths.home', return_value=tmp_path,
         ), mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
        outcome = _remediate_daemon_pidfile(_ctx(tmp_path))

    assert outcome.status == 'error'
    assert 'version could not be verified' in outcome.detail
    replace.assert_not_called()
    terminate.assert_not_called()


def test_termination_failure_returns_error(tmp_path):
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             return_value=True,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=42,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value=_health(42),
         ), mock.patch(
             'daecore.scripts.mcp_launcher._launcher_package_version',
             return_value='0.2.0',
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._terminate_pid',
             side_effect=RuntimeError('still alive'),
         ), mock.patch(
             'daecore.paths.home', return_value=tmp_path,
         ), mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
        outcome = _remediate_daemon_pidfile(_ctx(tmp_path))

    assert outcome.status == 'error'
    assert 'failed to stop' in outcome.detail


def test_health_pid_disagreement_refuses_automatic_replacement(tmp_path):
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             return_value=True,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=42,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value=_health(43),
         ), mock.patch(
             'daecore.paths.home', return_value=tmp_path,
         ), mock.patch.dict(os.environ, {'DAECORE_DAEMON_PORT': '7424'}):
        outcome = _remediate_daemon_pidfile(_ctx(tmp_path))

    assert outcome.status == 'prompt-required'
    assert 'disagree' in outcome.detail


def test_stale_runtime_repair_requires_health_pid_to_own_the_listener():
    with mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_port_bound',
             return_value=True,
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._daemon_health_payload',
             return_value={
                 **_health(43),
                 'runtime_fingerprint': 'stale',
             },
         ), mock.patch(
             'daecore.assurance.repair.actions.daemon._find_pid_owning_port',
             return_value=42,
         ), mock.patch(
             'daecore.daemon.identity.runtime_fingerprint',
             return_value='current',
         ):
        with pytest.raises(StaleDaemonPidUnavailable, match='listener owner'):
            _current_stale_daemon_pid()


def _finding(raw: str):
    return _daemon_pidfile_finding(_DaemonSnapshot(
        host='127.0.0.1',
        port=7424,
        tcp_alive=True,
        pidfile=Path('C:/daemon.pid'),
        pidfile_exists=True,
        pidfile_raw=raw,
        health_payload=None,
        current_fingerprint='runtime-current',
    ))


@pytest.mark.parametrize('raw', [
    json.dumps({'schema': 2, 'state': 'recovered'}),
    json.dumps({'schema': 2, 'state': 'running', 'pid': 0}),
])
def test_parseable_pidfile_without_a_positive_pid_warns(raw):
    finding = _finding(raw)
    assert finding.status == 'WARN'
    assert 'no valid process id' in finding.message


def test_current_pidfile_without_attachment_identity_warns():
    finding = _finding(json.dumps({
        'schema': 2,
        'state': 'running',
        'pid': 42,
        'host': '127.0.0.1',
        'port': 7424,
    }))
    assert finding.status == 'WARN'
    assert 'attachable daemon identity' in finding.message
