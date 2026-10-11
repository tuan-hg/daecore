"""Relocation signals only the daemon proven to own the source home."""
from __future__ import annotations

from daecore.cli.commands.relocate.move import _read_daemon_pid
from daecore.daemon import process_control as control
from daecore.daemon.pidfile import running_record, write_pidfile


def _write_running_pidfile(home, *, pid=4242):
    home.mkdir()
    write_pidfile(home / 'daemon.pid', running_record(
        pid=pid,
        host='127.0.0.1',
        port=7424,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='test',
        runtime_fingerprint='test-fingerprint',
        python_executable='python',
        config=None,
        attach_token='test-token',
    ))


def test_read_daemon_pid_requires_matching_live_health(monkeypatch, tmp_path):
    source = tmp_path / 'source-home'
    _write_running_pidfile(source)
    monkeypatch.setattr(control, 'daemon_health', lambda *_args, **_kwargs: {
        'pid': 4242,
        'version': 'test',
        'runtime_fingerprint': 'test-fingerprint',
        'drain': {'state': 'running'},
        'daecore_home': str(source),
    })

    assert _read_daemon_pid(source) == 4242


def test_read_daemon_pid_refuses_a_recycled_pid_from_another_home(monkeypatch, tmp_path):
    source = tmp_path / 'source-home'
    _write_running_pidfile(source)
    monkeypatch.setattr(control, 'daemon_health', lambda *_args, **_kwargs: {
        'pid': 4242,
        'version': 'test',
        'drain': {'state': 'running'},
        'daecore_home': str(tmp_path / 'different-home'),
    })

    assert _read_daemon_pid(source) is None
