"""`status --json` / `doctor --json` machine contract.

Exercises the status and doctor surfaces in the ``daemon_commands`` package:
``status --json`` reports lifecycle/daemon state; ``doctor --json`` reports
health-check findings. Both now wrap their existing payload in the versioned
envelope (additive-only -- no field dropped or renamed). ``ok`` reflects
envelope validity, never the health verdict: doctor's exit code stays keyed
on FAIL/ACTIVATION regardless of ``ok``, so a report full of FAILs is still
``ok: true`` (a complete, valid report) with exit 1 (an unhealthy system).

``status`` has no "empty" or "drift" state distinct from what "success" (S)
already parametrizes: it is a point-in-time snapshot of enabled/disabled +
daemon-alive state with no versioning/fingerprint axis, so daemon-alive and
daemon-not-alive (covered below) exhaust its success space -- there is no
third state and nothing to detect drift against.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import daemon_commands as dc
from daecore.cli import exit_codes
from daecore.daemon.maintenance.status import MaintenanceStatus
from daecore.doctor.signals import DoctorFinding
from daecore.sentinel.lifecycle import StatusReport


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _run_json(fn, args):
    """Run a `cmd_*` function under captured stdout; return (exit_code, obj)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def _run_text(fn, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(args)
    return code, buf.getvalue()


# --- status --json -----------------------------------------------------------


def _status_report(**overrides):
    base = dict(
        user_disabled=False,
        user_sentinel=Path('/home/.daecore/disabled'),
        project_disabled=None,
        project_sentinel=None,
        daecore_home=Path('/home/.daecore'),
        memory_store_present=True,
        notes=[],
    )
    base.update(overrides)
    return StatusReport(**base)


def _status_args(**kw):
    base = {'json': True, 'live': False, 'project_root': None}
    base.update(kw)
    return Namespace(**base)


def test_status_json_daemon_running_envelope_and_exit_zero():
    snapshot = {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': {'label': 'CUDA'}, 'models_warm': True,
        'idle_countdown_sec': 120,
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['daemon'] == {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': 'CUDA', 'models_warm': True, 'idle_countdown_sec': 120,
        'locked': {},
    }
    assert obj['maintenance'] == {
        'active': False,
        'integrity': 'ok',
        'operation': None,
        'posture': None,
        'daemon_was_running': None,
        'phase': 'open',
        'frozen_at': None,
        'recovery_required': False,
        'age_seconds': None,
        'detail': None,
    }
    # `sentinel_state` is the tri-state the gates actually read: status must
    # be able to NAME an unreadable sentinel instead of reporting 'enabled'
    # while every gated surface fails closed on the same probe.
    assert obj['user'] == {
        'disabled': False,
        'sentinel_path': str(Path('/home/.daecore/disabled')),
        'sentinel_state': 'enabled',
    }
    assert obj['project'] == {
        'disabled': None, 'sentinel_path': None, 'sentinel_state': None,
        'project_root': str(Path.cwd()),
    }
    assert obj['daecore_home'] == str(Path('/home/.daecore'))
    assert obj['memory_store_present'] is True
    assert obj['notes'] == []


def test_status_surfaces_live_update_coverage_queue_and_pause():
    # One workspace pause: daemon-level state stays 'active' (other
    # workspaces keep indexing), the paused scope surfaces through
    # `pauses`/`paused_scopes`, and its remedy renders as an action row.
    live_updates = {
        'corpus': {
            'state': 'active', 'watch_count': 2,
            'requested_watch_count': 2, 'queue_depth': 7,
            'dirty_scopes': 1,
            'paused_scopes': 1,
            'pause': None,
            'pauses': [{
                'scope': 'ws-a',
                'reason': 'passage_geometry_drift',
                'required_action': 'daecore refresh --all',
            }],
        },
        'native_memory': {
            'state': 'active', 'watch_count': 1,
            'requested_watch_count': 1, 'queue_depth': 0,
            'dirty_scopes': 0,
        },
    }
    snapshot = {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': {'label': 'DirectML'}, 'models_warm': True,
        'idle_countdown_sec': 120, 'live_updates': live_updates,
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(dc.cmd_status, _status_args())
        text_code, output = _run_text(dc.cmd_status, _status_args(json=False))

    assert code == text_code == exit_codes.OK
    assert obj['live_updates'] == live_updates
    assert 'live updates' in output
    assert '1 workspace(s) paused' in output
    assert 'daecore refresh --all' in output


def test_status_json_daemon_not_running_is_still_a_valid_success():
    snapshot = {
        'alive': False, 'host': None, 'port': None,
        'accelerator': None, 'models_warm': None, 'idle_countdown_sec': None,
        'locked': None,
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(dc.cmd_status, _status_args())

    # A cold daemon is a normal, common state -- not an error. Every daemon
    # field collapses to None (matching the pre-existing non-json fallback
    # logic), envelope stays ok:true, exit stays 0.
    assert code == exit_codes.OK
    assert obj['ok'] is True
    assert obj['daemon'] == {
        'alive': False, 'host': None, 'port': None,
        'accelerator': None, 'models_warm': None, 'idle_countdown_sec': None,
        'locked': None,
    }


def test_status_uses_authoritative_maintenance_fallback_for_partial_snapshot():
    fallback = MaintenanceStatus(
        active=True,
        integrity='invalid',
        operation='store restore',
        posture=None,
        daemon_was_running=None,
        phase='unknown',
        frozen_at=None,
        recovery_required=True,
        age_seconds=None,
        detail='maintenance manifest is unavailable',
    )
    snapshot = {'alive': False, 'maintenance': {}}
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot), \
         mock.patch(
             'daecore.daemon.maintenance.status.read_maintenance_status',
             return_value=fallback,
         ):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    assert obj['maintenance'] == fallback.as_dict()


def test_status_json_reports_active_maintenance_when_daemon_is_offline():
    maintenance = {
        'active': True,
        'integrity': 'ok',
        'operation': 'store-encryption',
        'posture': 'offline',
        'daemon_was_running': True,
        'phase': 'fenced',
        'frozen_at': '2026-07-17T12:00:00Z',
        'recovery_required': False,
        'age_seconds': 15.0,
        'detail': None,
    }
    snapshot = {'alive': False, 'maintenance': maintenance}
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.OK
    assert obj['maintenance'] == maintenance


def test_status_text_surfaces_damaged_maintenance_state():
    snapshot = {
        'alive': False,
        'maintenance': {
            'active': True,
            'integrity': 'invalid',
            'operation': None,
            'posture': None,
            'daemon_was_running': None,
            'phase': 'recovery_required',
            'frozen_at': None,
            'recovery_required': True,
            'age_seconds': None,
            'detail': 'maintenance intent hash mismatch',
        },
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot):
        code, output = _run_text(dc.cmd_status, _status_args(json=False))

    assert code == exit_codes.OK
    assert 'maintenance' in output
    assert 'invalid' in output
    assert 'maintenance intent hash mismatch' in output


def test_status_json_gatherer_failure_emits_error_envelope_and_exit_one():
    with mock.patch(
        'daecore.sentinel.lifecycle.status', side_effect=RuntimeError('sentinel unreadable'),
    ):
        code, obj = _run_json(dc.cmd_status, _status_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'sentinel unreadable' in obj['error']
    assert 'daemon' not in obj  # a failed probe has no partial report


def test_status_non_json_gatherer_failure_still_raises():
    # Off-contract path is unaffected by the new try/except: no --json means
    # no envelope to build, so the original "let it crash" behavior holds.
    with mock.patch('daecore.sentinel.lifecycle.status', side_effect=RuntimeError('boom')):
        with pytest.raises(RuntimeError, match='boom'):
            dc.cmd_status(_status_args(json=False))


# --- doctor --json -------------------------------------------------------


def _doctor_args(**kw):
    base = {
        'json': True, 'all': False, 'fix': False,
        'verbose': False, 'project_root': None, 'config': None,
    }
    base.update(kw)
    return Namespace(**base)


def _finding(name, status, message='ok') -> DoctorFinding:
    return DoctorFinding(name=name, status=status, message=message)


def test_doctor_json_clean_run_envelope_and_exit_zero():
    checks = [_finding('python', 'OK'), _finding('config', 'OK')]
    with mock.patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['status'] == 'ok'
    assert obj['summary'] == {'ok': 2, 'warn': 0, 'fail': 0, 'skip': 0, 'activation': 0}
    assert obj['checks'] == [
        {'name': 'python', 'status': 'OK', 'message': 'ok'},
        {'name': 'config', 'status': 'OK', 'message': 'ok'},
    ]


def test_doctor_json_with_fail_is_still_ok_true_but_exit_one():
    checks = [_finding('python', 'OK'), _finding('gpu', 'FAIL', 'no GPU runtime')]
    with mock.patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    # This is the core pinned semantic: ok == "the report is valid", not
    # "the system is healthy". A FAIL is a domain finding riding IN the
    # payload; envelope validity (ok) and health verdict (exit code) are
    # orthogonal.
    assert code == exit_codes.FAILED
    assert obj['ok'] is True
    assert obj['status'] == 'fail'
    failing = [c for c in obj['checks'] if c['status'] == 'FAIL']
    assert failing == [{'name': 'gpu', 'status': 'FAIL', 'message': 'no GPU runtime'}]


def test_doctor_json_activation_also_forces_exit_one_with_ok_true():
    # ACTIVATION (applicable-but-inactive) is doctor's other loud state --
    # zero FAILs but still a problem, and a distinct code path from the FAIL
    # branch in cmd_doctor's exit-code ternary.
    checks = [_finding('daemon-health', 'ACTIVATION', 'stale runtime fingerprint')]
    with mock.patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    assert code == exit_codes.FAILED
    assert obj['ok'] is True
    assert obj['summary']['fail'] == 0
    assert obj['summary']['activation'] == 1


def test_doctor_json_check_runner_failure_emits_error_envelope_and_exit_one():
    with mock.patch(
        'daecore.doctor.checks.run_all_checks', side_effect=RuntimeError('index unreadable'),
    ):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'index unreadable' in obj['error']
    assert 'checks' not in obj  # an internal error has no partial report


def test_doctor_json_report_build_failure_emits_error_envelope_and_exit_one():
    checks = [_finding('python', 'OK')]
    with mock.patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})), \
         mock.patch('daecore.doctor.checks.report', side_effect=RuntimeError('serialize boom')):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    assert code == exit_codes.FAILED
    assert obj['ok'] is False
    assert 'serialize boom' in obj['error']


def test_doctor_json_config_load_failure_is_a_domain_fail_not_an_internal_error():
    # A config that won't load short-circuits before any check runs, but it
    # is still a COMPLETE, valid report (one synthetic "config" FAIL) --
    # not a command-level internal error. ok stays true; only emit_error
    # (build/serialize failures) sets it false.
    with mock.patch.object(
        dc, '_doctor_global_config', side_effect=RuntimeError('bad toml'),
    ):
        code, obj = _run_json(dc.cmd_doctor, _doctor_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['status'] == 'fail'
    assert obj['summary'] == {'ok': 0, 'warn': 0, 'fail': 1, 'skip': 0}
    assert obj['checks'] == [{'name': 'config', 'status': 'FAIL', 'message': 'bad toml'}]
    assert obj['memory'] is None


def test_doctor_non_json_check_runner_failure_still_raises():
    with mock.patch(
        'daecore.doctor.checks.run_all_checks', side_effect=RuntimeError('boom'),
    ):
        with pytest.raises(RuntimeError, match='boom'):
            dc.cmd_doctor(_doctor_args(json=False))
