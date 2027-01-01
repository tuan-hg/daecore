"""The bundled relay takes the current lock file when a purge removed the one it opened."""
from __future__ import annotations

import os

import pytest

from tests.relay._support import load_relay


@pytest.fixture
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    else:
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
    return load_relay()


def _replaced_once(relay, monkeypatch) -> list:
    """Report the first lock as taken on a removed file, and check the rest for real."""
    checked = []
    real = relay.held_file_replaced

    def check(fd, path):
        checked.append(path)
        return len(checked) == 1 or real(fd, path)

    monkeypatch.setattr(relay, 'held_file_replaced', check)
    return checked


def test_the_spawn_election_takes_the_current_file_after_a_removal(relay, monkeypatch):
    checked = _replaced_once(relay, monkeypatch)
    monkeypatch.setattr(relay, 'settle_pending_spawn', lambda _home, **_k: True)

    with relay.daemon_spawn_election(relay.daecore_home()) as won:
        assert won is True

    assert checked == [relay.spawn_lock_path(relay.daecore_home())] * 2


def test_the_lifecycle_probe_reprobes_a_removed_file_once(relay, monkeypatch):
    path = relay.lifecycle_lock_path(relay.daecore_home())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')
    checked = _replaced_once(relay, monkeypatch)

    assert relay._native_lifecycle_spawn_refusal() is None
    assert checked == [path] * 2

    monkeypatch.setattr(relay, 'held_file_replaced', lambda _fd, _path: True)
    assert relay._native_lifecycle_spawn_refusal() == relay.maintenance_refusal(
        reason=f'cannot verify lifecycle control lease: {relay.PROBED_FILE_REPLACED}',
    )
