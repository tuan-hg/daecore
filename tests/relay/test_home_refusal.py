"""A relay starts the service only in a Daecore home: never in a folder a move left behind, a
set-aside copy, or a folder that is not there. It refuses before it creates anything."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.relay._support import load_relay


@pytest.fixture
def relay():
    return load_relay('daecore_mcp_relay_home_refusal_test')


def _listing(root):
    return sorted((path.relative_to(root).as_posix(), path.stat().st_size) for path in root.rglob('*'))


def _a_start_that_would_run(relay, monkeypatch):
    """Everything after the refusal is real except the child process itself, so a start that got
    past the refusal would write the boot log and its tracking files where the relay looks."""
    started = []
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['first']])
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    process = SimpleNamespace(poll=lambda: 0, outcome=lambda: 'failed')

    def spawn(cmd, *, boot_log=None, **_kwargs):
        started.append(cmd)
        if boot_log is not None:
            boot_log.close()
        return True, process

    monkeypatch.setattr(relay, 'spawn_daemon_process', spawn)
    return started


def test_a_relay_still_pointed_at_the_old_folder_starts_nothing_and_writes_nothing(
    relay, monkeypatch, tmp_path, capsys,
):
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    (old / 'records.jsonl').write_bytes(b'{}\n')
    (old / relay.SET_ASIDE_MARKER_NAME).write_text(
        json.dumps({'state': 'decaying', 'target': str(new)}), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(old))
    started = _a_start_that_would_run(relay, monkeypatch)
    before = _listing(old)

    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1) is False

    assert started == []
    assert _listing(old) == before
    note = capsys.readouterr().err
    assert f'Daecore moved to {new}. This app is still set to use {old}; run `daecore doctor`.' in note
    refusal = json.loads(note.strip().splitlines()[-1])
    assert refusal == {'kind': 'daecore.lifecycle.home-unavailable', 'status': 'moved', 'spawn_allowed': False,
                       'retryable': False, 'home': str(old), 'moved_to': str(new)}


def test_the_same_start_in_a_live_home_does_run(relay, monkeypatch, tmp_path):
    """The control for the test above: without a marker the stand-in child is started and its boot log is opened."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    started = _a_start_that_would_run(relay, monkeypatch)

    relay.maybe_spawn_daemon('127.0.0.1', 1234, 1)

    assert [cmd[0] for cmd in started] == ['first']
    assert _listing(home) != []


def test_a_set_aside_copy_is_refused_even_when_its_marker_cannot_be_read(relay, monkeypatch, tmp_path, capsys):
    copy = tmp_path / 'copy'
    copy.mkdir()
    (copy / relay.SET_ASIDE_MARKER_NAME).write_bytes(b'{broken')
    monkeypatch.setenv('DAECORE_HOME', str(copy))
    started = _a_start_that_would_run(relay, monkeypatch)
    before = _listing(copy)

    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1) is False

    assert started == [] and _listing(copy) == before
    assert f'{copy} is a set-aside copy, not a Daecore folder' in capsys.readouterr().err


def test_a_folder_that_is_not_there_is_never_created_by_a_start(relay, monkeypatch, tmp_path, capsys):
    """Once the old copy is removed, a program still pointed at it must not bring the folder back."""
    gone = tmp_path / 'removed'
    monkeypatch.setenv('DAECORE_HOME', str(gone))
    started = _a_start_that_would_run(relay, monkeypatch)

    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1) is False

    assert started == []
    assert not gone.exists()
    assert f'There is no Daecore at {gone}; run `daecore setup`.' in capsys.readouterr().err


def test_an_uninstall_explains_a_missing_folder_before_its_absence_does(relay, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'removed'))
    uninstalled = relay.uninstall_recovery_refusal(
        status='uninstalled', spawn_allowed=False, reason='Daecore is uninstalled; run daecore setup before startup')
    monkeypatch.setattr(relay, '_native_uninstall_spawn_refusal', lambda: uninstalled)

    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1) is False

    note = capsys.readouterr().err
    assert 'Daecore is uninstalled' in note and 'There is no Daecore at' not in note


def test_a_relay_started_in_the_old_folder_says_so_and_stops(relay, monkeypatch, tmp_path, capsys):
    """Daecore's own service answers on the port from the new folder. A relay that went on would call
    it another program and tell the person to stop it."""
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    (old / relay.SET_ASIDE_MARKER_NAME).write_text(
        json.dumps({'state': 'decaying', 'target': str(new)}), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(old))
    monkeypatch.setattr(relay, 'force_utf8_stdio', lambda: None)
    monkeypatch.setattr(relay, 'start_parent_watchdog', lambda: None)
    monkeypatch.setattr(relay, '_resolve_daemon_url', lambda: ('https://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False))
    monkeypatch.setattr(relay, 'tcp_alive', lambda *_a, **_k: True)
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    monkeypatch.setattr(relay, 'maybe_spawn_daemon', lambda *_a, **_k: pytest.fail('no start is tried'))
    monkeypatch.setattr(relay, 'run_relay', lambda **_kwargs: pytest.fail('the relay must not serve from here'))
    before = _listing(old)

    with pytest.raises(SystemExit) as stopped:
        relay.main()

    note = capsys.readouterr().err
    assert stopped.value.code == 2
    assert f'Daecore moved to {new}. This app is still set to use {old}' in note
    assert 'another program' not in note
    assert _listing(old) == before
