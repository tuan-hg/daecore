"""Every Daecore program resolves one home: the variable, then the pointer, then the default.

The package, the standalone relay and the launcher each carry the rule, generated from one source,
so the same contract runs against all three.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from tests.relay._support import SRC, load_relay

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_LOCAL_APP_DATA = 'F1B32785-6FBA-4FCF-9D55-7B8E7F157091'
_PROFILE = '5E6C858F-0E22-4760-9AFE-EA3317B67173'


@pytest.fixture(params=['package', 'relay', 'launcher'])
def program(request):
    if request.param == 'package':
        from daecore.relay_support import home_location
        return home_location
    if request.param == 'relay':
        return load_relay()
    import _daecore_entry
    return _daecore_entry


def _point_at(program, home: Path) -> Path:
    """Record ``home`` as the writer does: a new file replaces the old one, never an edit in place.

    Readers rely on that: a file with the same identity, size and modification time is one they
    already read, and two in-place writes of the same length within one clock tick look the same.
    """
    pointer = program.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    staged = pointer.with_name(pointer.name + '.new')
    staged.write_bytes(program.encode_home_pointer(home))
    os.replace(staged, pointer)
    return pointer


def _sealed(program, **fields) -> bytes:
    fields['sha256'] = program.home_pointer_digest(fields)
    return json.dumps(fields).encode('utf-8')


def test_without_a_pointer_the_home_is_the_default(program):
    assert program.daecore_home() == Path.home() / '.daecore'


def test_a_process_without_the_variable_follows_the_pointer_on_every_look(program, tmp_path):
    """A terminal or assistant app that started before a move reads the pointer again each time."""
    _point_at(program, tmp_path / 'first')
    assert program.daecore_home() == tmp_path / 'first'

    _point_at(program, tmp_path / 'moved')
    assert program.daecore_home() == tmp_path / 'moved'


def test_a_cached_location_still_requires_a_single_link(program, tmp_path):
    pointer = _point_at(program, tmp_path / 'original')
    assert program.daecore_home() == tmp_path / 'original'
    alias = tmp_path / 'alias'
    os.link(pointer, alias)
    with pytest.raises(program.HomePointerError):
        program.daecore_home()
    assert pointer.samefile(alias)
    _point_at(program, tmp_path / 'replacement')
    assert program.daecore_home() == tmp_path / 'replacement'


def test_an_explicitly_set_variable_outranks_the_pointer(program, tmp_path, monkeypatch):
    _point_at(program, tmp_path / 'recorded')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'override'))
    assert program.daecore_home() == (tmp_path / 'override').resolve()

    monkeypatch.setenv('DAECORE_HOME', '   ')
    assert program.daecore_home() == tmp_path / 'recorded'


def test_a_pointer_from_a_later_release_still_resolves(program, tmp_path):
    """A launcher's reader freezes, so it reads the home and ignores what a later release adds."""
    pointer = program.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(_sealed(program, version=2, home=str(tmp_path / 'later'), set_at='2030-01-01T00:00:00Z',
                                journal=None, moved_by='a field this reader does not know'))
    assert program.daecore_home() == tmp_path / 'later'


def _damage(program, tmp_path) -> dict[str, bytes]:
    home = str(tmp_path / 'home')
    tampered = json.loads(program.encode_home_pointer(tmp_path / 'home'))
    tampered['home'] = str(tmp_path / 'elsewhere')
    return {
        'empty': b'',
        'not JSON': b'{"home": ',
        'not an object': b'[]',
        'no digest': json.dumps({'version': 1, 'home': home}).encode(),
        'edited after sealing': json.dumps(tampered).encode(),
        'relative home': _sealed(program, version=1, home='relative/home'),
        'no home': _sealed(program, version=1),
        'oversized': _sealed(program, version=1, home=home, padding='x' * program.HOME_POINTER_MAX_BYTES),
    }


@pytest.mark.parametrize('kind', [
    'empty', 'not JSON', 'not an object', 'no digest', 'edited after sealing', 'relative home', 'no home',
    'oversized',
])
def test_a_pointer_that_cannot_be_trusted_resolves_no_home(program, tmp_path, kind):
    """Falling back to the default here is how a second, empty installation would appear."""
    pointer = program.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(_damage(program, tmp_path)[kind])

    with pytest.raises(program.HomePointerError) as refused:
        program.daecore_home()

    assert str(pointer) in str(refused.value) and 'daecore setup' in str(refused.value)


def test_a_folder_where_the_pointer_belongs_resolves_no_home(program):
    """Setup replaces a damaged file but never removes a folder, so the error says to move it."""
    program.home_pointer_path().mkdir(parents=True)
    with pytest.raises(program.HomePointerError) as refused:
        program.daecore_home()
    assert 'move that folder away first' in str(refused.value)


def test_the_variable_still_resolves_past_a_damaged_pointer(program, tmp_path, monkeypatch):
    """The repair a damaged pointer names must not depend on the pointer."""
    pointer = program.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(b'damaged')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    assert program.daecore_home() == (tmp_path / 'home').resolve()


@pytest.mark.skipif(os.name != 'nt', reason='Windows account folders')
def test_a_program_started_with_no_environment_finds_the_pointer(program, tmp_path, monkeypatch):
    """A host that passes its relay no environment still reaches the control directory."""
    for name in ('LOCALAPPDATA', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH', 'HOME'):
        monkeypatch.delenv(name, raising=False)
    account = {_LOCAL_APP_DATA: tmp_path / 'Local', _PROFILE: tmp_path / 'profile'}
    monkeypatch.setattr(program, 'windows_known_folder', account.__getitem__)

    assert program.daecore_home() == tmp_path / 'profile' / '.daecore'

    pointer = _point_at(program, tmp_path / 'moved')
    assert pointer == (tmp_path / 'Local').resolve() / 'DaecoreControl' / 'control' / 'home.json'
    assert program.daecore_home() == tmp_path / 'moved'


@pytest.mark.skipif(os.name != 'nt', reason='Windows account folders')
def test_windows_names_the_account_folders_without_the_environment(monkeypatch):
    """The real lookup, read-only, through the relay's own copy."""
    relay = load_relay()
    expected = {_LOCAL_APP_DATA: os.environ.get('LOCALAPPDATA'), _PROFILE: os.environ.get('USERPROFILE')}
    for name in ('LOCALAPPDATA', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH'):
        monkeypatch.delenv(name, raising=False)
    for folder_id in expected:
        found = relay.windows_known_folder(folder_id)
        assert found.is_absolute() and found.is_dir()


def test_the_relay_reads_the_moved_homes_daemon_record_on_its_next_look(tmp_path):
    """A relay whose daemon went away with a move finds the new daemon's record, not the old one."""
    relay = load_relay()
    for name, port in (('before', 7500), ('after', 7600)):
        home = tmp_path / name
        home.mkdir()
        (home / 'daemon.pid').write_text(json.dumps(
            {'schema': 3, 'pid': 4321, 'state': 'running', 'host': '127.0.0.1', 'port': port}), encoding='utf-8')

    _point_at(relay, tmp_path / 'before')
    assert relay._resolve_daemon_url()[2] == 7500

    _point_at(relay, tmp_path / 'after')
    assert relay._resolve_daemon_url()[2] == 7600


def test_a_running_relay_reconnects_to_the_daemon_of_the_moved_home(tmp_path):
    """A relay that outlives a move proves the daemon it reconnects to from the moved home's record.

    The address stays the same across a move, so only the record tells the two daemons apart.
    """
    relay = load_relay()
    for name, pid in (('before', 4321), ('after', 8765)):
        home = tmp_path / name
        home.mkdir()
        (home / 'daemon.pid').write_text(json.dumps(
            {'schema': 3, 'pid': pid, 'state': 'running', 'host': '127.0.0.1', 'port': 7500}), encoding='utf-8')
    relay.post_jsonrpc = lambda url, payload, **_options: [
        {'jsonrpc': '2.0', 'id': payload['id'], 'result': {'capabilities': {'tools': {}}}}]
    state = relay._RelayState(
        endpoint=relay.RelayEndpoint('http://127.0.0.1:7500/mcp', '127.0.0.1', 7500, 1.0, False), timeout=5.0)
    attempt = state.observe_downstream({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})

    def reconnect():
        return state.refresh(lambda current, timeout: relay._discover(state, current, timeout=timeout), attempt)

    _point_at(relay, tmp_path / 'before')
    assert reconnect() is True and state.connection.generation[2] == '4321'
    epoch = state.epoch

    _point_at(relay, tmp_path / 'after')
    assert reconnect() is True and state.connection.attached is True
    assert state.connection.generation[2] == '8765' and state.epoch == epoch + 1
