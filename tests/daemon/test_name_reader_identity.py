"""Passive names reads accept only the current installation's live daemon start."""
import os
import sys

import pytest

from daecore.config import authority_config_path
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.process_control import owned_daemon_start
from daecore.paths import home
from daecore.relay_support.processes import process_start_token
from tests._helpers.daemon_tls import fixture_certificate


def publish(**changes):
    token = process_start_token(os.getpid())
    assert token is not None
    record = running_record(pid=os.getpid(), host='127.0.0.1', port=7424, started_at=1.,
        version='0.1.0', runtime_fingerprint='test-runtime', python_executable=sys.executable,
        config=str(authority_config_path()), attach_token='test-attachment',
        tls_certificate=fixture_certificate(), process_start_token=token)
    record.update(changes)
    write_pidfile(home() / 'daemon.pid', record)
    return os.getpid(), token


def test_native_start_and_installation_owner_are_both_required():
    assert owned_daemon_start() is None
    expected = publish()
    assert owned_daemon_start() == expected


@pytest.mark.parametrize('changed', [
    {'config': 'C:/not-this-installation/daecore.toml'},
    {'process_start_token': '1'}, {'process_start_token': None},
    {'state': 'draining'}, {'python_executable': 'C:/another-runtime/python.exe'},
    {'schema': 999},
])
def test_wrong_or_unproved_daemon_cannot_make_retained_scans_current(changed):
    publish(**changed)
    assert owned_daemon_start() is None


def test_unavailable_native_identity_cannot_confirm_the_pidfile(monkeypatch):
    publish()
    monkeypatch.setattr('daecore.relay_support.processes.process_start_token', lambda _pid: None)
    assert owned_daemon_start() is None
