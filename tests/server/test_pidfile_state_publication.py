"""Transport-side pidfile state transitions follow the daemon's actual pidfile.

`serve` binds the published pidfile path into the transport before boot, so a
`--pidfile` override carries the draining/running state transitions too. The
default-home fallback only applies when no path was bound (direct transport
use in tests)."""
from __future__ import annotations

import json
import os

import pytest

from daecore.daemon import pidfile as pidfile_mod
from daecore.server import maintenance as server_maintenance
from tests._helpers.daemon_tls import fixture_certificate


def _record(pid: int) -> dict:
    return pidfile_mod.running_record(tls_certificate=fixture_certificate(),
        pid=pid,
        host='127.0.0.1',
        port=7424,
        started_at=1.0,
        tool_timeout_sec=30.0,
        version='0.0.0',
        runtime_fingerprint='fp',
        python_executable='py',
        config=None,
        attach_token='tok',
        process_start_token='133000000000000000',
    )


@pytest.fixture
def _unbound_pidfile_path(monkeypatch):
    """Isolate the module-global binding from other tests in this worker."""
    monkeypatch.setattr(server_maintenance, '_PIDFILE_PATH', None)


def test_draining_lands_in_the_bound_override_pidfile(
    tmp_path, monkeypatch, _unbound_pidfile_path,
):
    override = tmp_path / 'alt' / 'daemon.pid'
    override.parent.mkdir(parents=True)
    pidfile_mod.write_pidfile(override, _record(pid=os.getpid()))
    default_home = tmp_path / 'home'
    default_home.mkdir()
    monkeypatch.setattr('daecore.paths.home', lambda: default_home)

    server_maintenance.set_pidfile_path(override)
    server_maintenance.publish_pidfile_state_draining()

    doc = json.loads(override.read_text())
    assert doc['state'] == 'draining'
    # Identity fields survive the transition (same-pid rewrite).
    assert doc['attach_token'] == 'tok'
    assert doc['port'] == 7424
    assert doc['process_start_token'] == '133000000000000000'
    # Nothing was written into the default location: with a bound override,
    # the default path may belong to a different daemon's record.
    assert not (default_home / 'daemon.pid').exists()


def test_unbound_path_falls_back_to_the_default_home(
    tmp_path, monkeypatch, _unbound_pidfile_path,
):
    default_home = tmp_path / 'home'
    default_home.mkdir()
    pidfile_path = default_home / 'daemon.pid'
    pidfile_mod.write_pidfile(pidfile_path, _record(pid=os.getpid()))
    monkeypatch.setattr('daecore.paths.home', lambda: default_home)

    server_maintenance.publish_pidfile_state_draining()

    assert json.loads(pidfile_path.read_text())['state'] == 'draining'


def test_missing_pidfile_is_left_unpublished(
    tmp_path, monkeypatch, _unbound_pidfile_path,
):
    """Pre-publication drain: the bind-time writer re-checks the drain state
    after writing, so nothing may create a pidfile here."""
    default_home = tmp_path / 'home'
    default_home.mkdir()
    monkeypatch.setattr('daecore.paths.home', lambda: default_home)

    server_maintenance.publish_pidfile_state_draining()

    assert not (default_home / 'daemon.pid').exists()
def test_releasing_the_binding_restores_default_pidfile_publication(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    default = tmp_path / 'daemon.pid'
    override = tmp_path / 'custom.pid'
    for path in (default, override):
        pidfile_mod.write_pidfile(path, _record(pid=os.getpid()))
    server_maintenance.set_pidfile_path(override)
    server_maintenance.set_pidfile_path(None)
    server_maintenance.publish_pidfile_state_draining()
    assert json.loads(default.read_text(encoding='utf-8'))['state'] == 'draining'
    assert json.loads(override.read_text(encoding='utf-8'))['state'] == 'running'
