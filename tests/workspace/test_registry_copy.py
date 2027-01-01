"""The workspace list's last good copy: who keeps it, when it stands in for the list, and how the list comes back.

Real: the files, their lock and every writer. Damage is written the way an editor or a power loss leaves it.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace

import pytest

from daecore import _atomic_file, file_read
from daecore.daemon_process import workspace_list
from daecore.daemon_process.workspace_list import WorkspaceListKeeper
from daecore.paths import home
from daecore.workspace.registry import (
    Registry,
    RegistryError,
    WorkspaceEntry,
    keep_registry_copy,
    load_registry,
    load_registry_cached,
    put_registry_back,
    registry_copy_path,
    registry_is_lost,
    registry_path,
    registry_writer_lock,
)
from daecore.workspace.registry_changes import set_workspace_disabled
from tests._helpers.workspace_registry import register_workspace, save_registry

pytestmark = pytest.mark.usefixtures('isolated_daecore_home')

NOTES, PHOTOS = 'ws-aaaaaaaaaa', 'ws-bbbbbbbbbb'
DAMAGE = {
    'a typing mistake': lambda data: data + b'\nbroken = \n',
    'cut short': lambda data: data[:data.rindex(b'"')],
    'empty': lambda data: b'',
    'only zeros': lambda data: b'\0' * len(data),
    'not UTF-8': lambda data: data.replace(b'display_name = "', b'display_name = "\xff', 1),
    'a value out of range': lambda data: data.replace(b'added_at', b'availability = "sometimes"\nadded_at', 1),
    'an unknown key': lambda data: data.replace(b'added_at', b'colour = "red"\nadded_at', 1),
    'a workspace twice': lambda data: data + data[data.index(b'[[workspaces]]'):],
    'no version': lambda data: data.replace(b'registry_version = 3', b''),
    'nested too deeply': lambda data: data + b'x = ' + b'[' * 5000,
}


def damaged_file():
    return home() / 'workspaces.damaged.toml'


@pytest.fixture
def added(tmp_path) -> Registry:
    """Two added folders, and the list and copy that adding them wrote."""
    for key, name in ((NOTES, 'notes'), (PHOTOS, 'photos')):
        (tmp_path / name).mkdir()
        register_workspace(WorkspaceEntry(key, name, str(tmp_path / name), added_at='2026-12-31T00:00:00Z'))
    return load_registry()


@pytest.fixture(params=[*DAMAGE, 'gone'])
def lost(added, request) -> bytes | None:
    """The list damaged in one way, or gone. The value is what its file now holds."""
    if request.param == 'gone':
        registry_path().unlink()
        return None
    held = DAMAGE[request.param](registry_path().read_bytes())
    registry_path().write_bytes(held)
    return held


def test_every_change_reaches_the_copy(added):
    seen = set()
    for change in (lambda: None, lambda: set_workspace_disabled(PHOTOS, True),
                   lambda: save_registry(replace(load_registry(), workspaces=added.workspaces[:1])),
                   lambda: save_registry(Registry())):
        change()
        assert registry_copy_path().read_bytes() == registry_path().read_bytes()
        seen.add(registry_copy_path().read_bytes())
    assert len(seen) == 4


def test_a_lost_list_is_read_from_its_copy_and_reading_writes_nothing(added, lost):
    before = {path.name: path.read_bytes() for path in home().iterdir() if path.is_file()}

    assert load_registry() == load_registry_cached() == load_registry(home()) == added
    assert registry_is_lost()

    assert {path.name: path.read_bytes() for path in home().iterdir() if path.is_file()} == before
    assert before.get('workspaces.toml') == lost


def test_the_next_change_puts_a_lost_list_back(added, lost):
    set_workspace_disabled(PHOTOS, True)

    assert [(entry.workspace_id, entry.disabled) for entry in load_registry().workspaces] == [(NOTES, False), (PHOTOS, True)]
    assert registry_path().read_bytes() == registry_copy_path().read_bytes() and not registry_is_lost()
    assert (damaged_file().read_bytes() if damaged_file().exists() else None) == lost


def test_a_lost_list_is_put_back_as_it_was(added, lost):
    with registry_writer_lock():
        assert put_registry_back(lost)
        assert not put_registry_back(registry_path().read_bytes()), 'a good list is left alone'

    assert load_registry() == added and registry_path().read_bytes() == registry_copy_path().read_bytes()
    assert (damaged_file().read_bytes() if damaged_file().exists() else None) == lost


@pytest.mark.parametrize('now', [b'registry_version = 3\n[[workspaces]]\nworkspace_id = "', None])
def test_a_save_in_progress_is_left_alone(added, now):
    """The file changed since the service saw the damage: a person is saving it, or has just deleted it."""
    seen = b'registry_version = '
    registry_path().write_bytes(now) if now is not None else registry_path().unlink()

    with registry_writer_lock():
        assert not put_registry_back(seen)

    assert (registry_path().read_bytes() if registry_path().exists() else None) == now
    assert not damaged_file().exists()


@pytest.mark.parametrize('version', ['2', '4', '4\nsomething_new = true'])
def test_a_list_from_another_version_is_reported_and_kept(added, version):
    """It may hold what this release cannot know, so neither the copy nor a change may take its place."""
    other = registry_path().read_bytes().replace(b'registry_version = 3', f'registry_version = {version}'.encode())
    registry_path().write_bytes(other)

    for use in (load_registry, load_registry_cached, lambda: set_workspace_disabled(PHOTOS, True)):
        with pytest.raises(RegistryError, match=f'registry_version={version[0]}; this Daecore expects 3; run the Daecore '):
            use()

    assert not registry_is_lost() and registry_path().read_bytes() == other


def test_a_list_that_cannot_be_opened_is_reported_and_kept(added):
    registry_path().unlink()
    registry_path().mkdir()

    for use in (load_registry, lambda: set_workspace_disabled(PHOTOS, True)):
        with pytest.raises(RegistryError, match='cannot be read') as failure:
            use()
        assert isinstance(failure.value.__cause__, OSError) and home().name not in failure.value.brief
        assert failure.value.brief.endswith('; close the program that has it open, or give your account access to it')

    assert not registry_is_lost() and registry_path().is_dir()


@pytest.mark.skipif(os.name != 'nt', reason='only Windows refuses a file because another program has it open')
def test_a_list_that_a_scanner_holds_for_a_moment_is_read(added, monkeypatch):
    read, refused = file_read.open_shared_read, []

    def held_at_first(path):
        if not refused:
            refused.append(path)
            raise PermissionError(13, 'Access is denied')
        return read(path)

    monkeypatch.setattr(file_read, 'open_shared_read', held_at_first)
    registry_copy_path().unlink()

    assert load_registry() == added and refused == [registry_path()]


@pytest.mark.parametrize('copy', [None, b'also [not a list'])
def test_without_a_good_copy_the_error_names_the_file_and_the_place(added, copy):
    registry_path().write_bytes(DAMAGE['a typing mistake'](registry_path().read_bytes()))
    registry_copy_path().unlink() if copy is None else registry_copy_path().write_bytes(copy)
    before = registry_path().read_bytes()

    with pytest.raises(RegistryError, match='is damaged: .*line [0-9]+') as failure:
        load_registry()
    assert str(registry_path()) in failure.value.problem and failure.value.repair in str(failure.value)
    with pytest.raises(RegistryError):
        set_workspace_disabled(PHOTOS, True)

    assert not registry_is_lost() and registry_path().read_bytes() == before


PRIVATE = 'diaryofmine'  # In lower case, as folders are compared on Windows and macOS.
VOLUME = '\\\\\\\\?\\\\Volume{' + PRIVATE + '}\\\\'
# One entry for each way to read a stored value, and what the error then says.
SPOILED = {
    'registry_version': (PRIVATE, 'registry_version is missing or not a whole number'),
    'workspace_id': (PRIVATE, 'workspaces[0]: source_ref does not end in the first characters of workspace_id'),
    'display_name': ([PRIVATE], 'workspaces[0].display_name is not text'),
    'root_path': ([PRIVATE], 'workspaces[0].root_path is missing or not text'),
    'git_remote': ([PRIVATE], 'workspaces[0].git_remote is not text'),
    'added_at': ([PRIVATE], 'workspaces[0].added_at is not text'),
    'disabled': (PRIVATE, 'workspaces[0].disabled is not true or false'),
    'source_ref': (PRIVATE, 'workspaces[0]: source_ref does not end in the first characters of workspace_id'),
    'availability': (PRIVATE, 'workspaces[0]: workspace availability is invalid'),
    'missing_since': (PRIVATE, 'workspaces[0]: workspace missing_since must be'),
    'root_identity': (PRIVATE, 'workspaces[0]: Expecting value: line 1'),
    'root_identity of another shape': (f'["{PRIVATE}"]', 'workspaces[0]: invalid workspace filesystem identity'),
    'root_identity with another volume': (f'[1,2,3,"{PRIVATE}"]', 'workspaces[0]: invalid workspace volume identity'),
    'root_identity with a damaged volume': (f'[1,2,3,"{VOLUME}"]', 'workspaces[0]: badly formed hexadecimal UUID'),
    'availability_revision': (PRIVATE, 'workspaces[0]: workspace availability_revision must be'),
}


def _told(held: bytes) -> RegistryError:
    registry_path().write_bytes(held)
    with pytest.raises(RegistryError) as failure:
        load_registry()
    assert failure.value.repair in failure.value.brief and failure.value.brief in str(failure.value).replace(str(home()), '')
    return failure.value


def _list_of(*rows: dict, **top) -> bytes:
    def lines(table): return [f'{key} = {json.dumps(value)}' for key, value in table.items()]
    return '\n'.join([*lines({'registry_version': 3} | top), *(line for row in rows for line in ['[[workspaces]]', *lines(row)])]).encode()


def _row(key=NOTES, **values) -> dict:
    return {'workspace_id': key, 'root_path': f'C:/{PRIVATE}/{key}', 'source_ref': f'{PRIVATE}@{key[3:11]}'} | values


@pytest.mark.parametrize('field', SPOILED)
def test_an_error_names_the_place_and_never_a_stored_value(added, field):
    """Doctor keeps the error after the repair, and a folder or a name can be private."""
    registry_copy_path().unlink()
    value, says = SPOILED[field]
    name = field.split()[0]
    held = _list_of(_row(), registry_version=value) if name == 'registry_version' else _list_of(_row(**{name: value}))

    brief = _told(held).brief

    assert brief.startswith(f'workspaces.toml is damaged: {says}') and PRIVATE not in brief


@pytest.mark.parametrize(('held', 'says'), [
    (_list_of(_row(), _row()), 'two workspaces have the same workspace_id'),
    (_list_of(_row(), _row(PHOTOS, root_path=f'C:/{PRIVATE}/{NOTES}')), 'two workspaces have the same folder'),
    (_list_of(_row(), _row(NOTES + 'zz')), 'two workspaces have the same first characters of workspace_id'),
    (_list_of(_row('ws-', source_ref=f'{PRIVATE}@')), 'workspaces[0]: workspace_id has nothing after its prefix'),
    (_list_of(workspaces=PRIVATE), 'workspaces is not an array of tables'),
    (_list_of(workspaces=[PRIVATE]), 'workspaces[0] is not a table'),
    (f'[{PRIVATE}]\n[{PRIVATE}]\n'.encode(), 'it is not valid TOML at line 2, column '),
    (f'{PRIVATE} = "'.encode(), 'it is not valid TOML at end of document'),
])
def test_an_error_about_the_whole_list_quotes_nothing_either(added, held, says):
    registry_copy_path().unlink()
    brief = _told(held).brief
    assert brief.startswith(f'workspaces.toml is damaged: {says}') and PRIVATE not in brief


def test_an_error_names_a_key_no_daecore_writes(added):
    registry_copy_path().unlink()
    assert _told(_list_of(_row(colour=PRIVATE))).brief.startswith(
        'workspaces.toml is damaged: workspaces[0] has unknown keys: colour; ')


def test_a_missing_list_beside_a_damaged_copy_is_not_an_empty_list(added):
    registry_path().unlink()
    registry_copy_path().write_bytes(b'')

    with pytest.raises(RegistryError, match=re.escape(str(registry_copy_path()))):
        load_registry()


def test_a_home_without_a_list_gets_no_copy():
    home().mkdir(parents=True, exist_ok=True)
    with registry_writer_lock():
        keep_registry_copy(load_registry())
        assert not put_registry_back(None)

    assert load_registry() == Registry() and not registry_is_lost()
    assert not registry_path().exists() and not registry_copy_path().exists()


def test_a_copy_that_cannot_be_written_does_not_fail_the_change(added, monkeypatch):
    publish, before = _atomic_file.publish_bytes, registry_copy_path().read_bytes()

    def refuse_the_copy(dest, *args, **kwargs):
        if dest == registry_copy_path():
            raise PermissionError('another program has the file open')
        return publish(dest, *args, **kwargs)

    monkeypatch.setattr(_atomic_file, 'publish_bytes', refuse_the_copy)
    assert set_workspace_disabled(PHOTOS, True).disabled

    assert load_registry().get(PHOTOS).disabled and registry_copy_path().read_bytes() == before


# The running service.

def _restored() -> list[str]:
    log = home() / 'reindex_events.jsonl'
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    return [row['state'] for row in rows if row['kind'] == 'workspace_list_restored']


def test_the_service_puts_a_lost_list_back_at_its_second_look(added, lost):
    keeper = WorkspaceListKeeper()
    keeper.look()
    assert registry_is_lost() and not damaged_file().exists()

    for _ in range(3):
        keeper.look()

    assert load_registry() == added and registry_path().read_bytes() == registry_copy_path().read_bytes()
    assert (damaged_file().read_bytes() if damaged_file().exists() else None) == lost
    assert _restored() == ['gone' if lost is None else 'damaged']


def test_the_service_judges_an_unchanged_list_once(added, monkeypatch):
    judged = []
    monkeypatch.setattr(workspace_list, 'registry_is_lost', lambda: judged.append(None) or registry_is_lost())
    keeper = WorkspaceListKeeper()
    for _ in range(5):
        keeper.look()
    assert len(judged) == 1


def test_the_service_waits_while_a_person_saves_the_list(added):
    keeper, whole = WorkspaceListKeeper(), registry_path().read_bytes()
    edited = whole.replace(b'"photos"', b'"pictures"')
    for held in (whole, whole, edited[:200], edited[:250], edited[:300], edited, edited, edited):
        registry_path().write_bytes(held)
        keeper.look()

    assert registry_path().read_bytes() == edited and not damaged_file().exists() and _restored() == []


def test_the_service_waits_for_maintenance_before_it_puts_the_list_back(added):
    """Turning Daecore off stands for every reason that background work must not write now."""
    keeper, switch = WorkspaceListKeeper(), home() / 'disabled'
    switch.write_text('{}', encoding='utf-8')
    registry_path().write_bytes(b'')
    for _ in range(3):
        keeper.look()
    assert registry_path().read_bytes() == b''

    switch.unlink()
    keeper.look()
    assert load_registry() == added and not registry_is_lost()


def test_the_service_leaves_a_list_from_another_version(added):
    keeper = WorkspaceListKeeper()
    newer = registry_path().read_bytes().replace(b'registry_version = 3', b'registry_version = 4')
    registry_path().write_bytes(newer)
    for _ in range(3):
        keeper.look()
    assert registry_path().read_bytes() == newer and _restored() == []
