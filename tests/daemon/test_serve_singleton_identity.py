"""Serve adopts a singleton only when pidfile and live health name one PID."""
from __future__ import annotations

import os
import socket
import sys

from daecore.daemon import serve
from daecore.daemon.pidfile import running_record, write_pidfile
from tests._helpers.daemon_tls import fixture_certificate


def _record(pid: int, config: str) -> dict:
    return running_record(tls_certificate=fixture_certificate(),
        pid=pid,
        host='127.0.0.1',
        port=7424,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='test',
        runtime_fingerprint='fp',
        python_executable=sys.executable,
        config=config,
        attach_token='token',
    )


def _live_socket(monkeypatch):
    class _Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(socket, 'create_connection', lambda *_a, **_k: _Socket())


def test_singleton_accepts_matching_pidfile_and_health(monkeypatch, tmp_path):
    config = tmp_path / 'daecore.toml'
    pidfile = tmp_path / 'daemon.pid'
    write_pidfile(pidfile, _record(os.getpid(), str(config)))
    _live_socket(monkeypatch)
    monkeypatch.setattr(serve, '_effective_config_identity', lambda: str(config))
    monkeypatch.setattr(
        'daecore.daemon.process_control.daemon_health',
        lambda *_a, **_k: {
            'pid': os.getpid(),
            'version': 'test',
            'drain': {},
        },
    )

    assert serve._check_singleton('127.0.0.1', 7424, pidfile) == 0


def test_singleton_refuses_a_recycled_pidfile_bound_to_another_listener(
    monkeypatch, tmp_path,
):
    config = tmp_path / 'daecore.toml'
    pidfile = tmp_path / 'daemon.pid'
    write_pidfile(pidfile, _record(os.getpid(), str(config)))
    _live_socket(monkeypatch)
    monkeypatch.setattr(serve, '_effective_config_identity', lambda: str(config))
    monkeypatch.setattr(
        'daecore.daemon.process_control.daemon_health',
        lambda *_a, **_k: {
            'pid': os.getpid() + 1,
            'version': 'test',
            'drain': {},
        },
    )

    assert serve._check_singleton('127.0.0.1', 7424, pidfile) == 2
