"""What a person, a clean-up tool or a stopped process does to Daecore's folders ends neither reading nor an uninstall."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.document_extraction import windows_launcher
from daecore.reader_sandbox import access, copy_swap
from daecore.reader_sandbox import installation as provision
from daecore.reader_sandbox.private_copy import PrivateCopy
from daecore.reader_sandbox.profile import ReaderProfile
from daecore.reader_sandbox.record import RecordFile
from tests.reader_sandbox.test_installation import installs as installs
from tests.reader_sandbox.test_installation import runtime, state
from tests.setup.test_uninstall import fake_home as fake_home

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows decoder provisioning')


class Reader:
    """An installation whose current and previous runtime are set up and measured."""

    def __init__(self, owner, name):
        self.owner, self.name, self.home = owner, name, owner.home
        self.record = owner.file.path
        self.kept, self.base, _ = runtime(self.home, '1')
        self.root, _, self.site = runtime(self.home, '2')
        for path in (self.kept, self.root):
            owner.select(path)
            hold(self.home, path)
        self.sid = state(owner)['sid']
        self.storage = Path(state(owner)['storage']['path'])

    def move_to(self, home):
        """Go on as Daecore does from a home at another place."""
        os.environ['DAECORE_HOME'] = str(home)
        self.home, self.owner = home, provision.Installation(home)
        self.kept, self.root = (home / 'runtime' / path.name for path in (self.kept, self.root))
        self.site = self.root / 'Lib' / 'site-packages'

    def set_up(self, home):
        """What setup leaves in a new home before it comes to the reader."""
        from daecore.security.key_material import home_identity

        home.mkdir()
        home_identity(home=home, create=True)
        self.move_to(home)
        for path in (self.kept, self.root):
            runtime(home, path.name.removeprefix('daecore-'))


def hold(home, path):
    from daecore.document_extraction import level

    held = dict.fromkeys(level.protections(sys.platform), 'denied')
    assert level.RuntimeLevel(home, path).check(lambda _: held, force=True).state == 'held'


def measured(reader):
    from daecore.document_extraction import level

    return level.RuntimeLevel(reader.home, reader.root).observed().state


def assert_ready(reader):
    """Reading works, only the reader's own copy and Python are open to it, and the record says what is there."""
    from tests._helpers.windows_decoder_profile import has_entry, profile_storage

    assert reader.owner.program(reader.root)
    now = state(reader.owner)
    copy = PrivateCopy(reader.root)
    assert has_entry(reader.base / 'python.exe', now['sid']) and has_entry(copy.entry, now['sid'])
    assert not has_entry(reader.site, now['sid']) and not has_entry(profile_storage(now['sid']), now['sid'])
    assert copy.entry.read_bytes() == (reader.site / PrivateCopy.ENTRY).read_bytes()
    assert now['phase'] == 'active' and now['runtimes'][reader.root.name]['tree'] == access.identity(copy.root)
    assert now['storage']['identity'] == access.identity(Path(now['storage']['path']))
    for name, note in now['runtimes'].items():
        assert note['identity'] == access.identity(reader.home / 'runtime' / name)


def assert_nothing_left(reader, *sids):
    from tests._helpers.windows_decoder_profile import has_entry

    assert not reader.record.exists() and not ReaderProfile(reader.name).registered() and not reader.storage.parent.exists()
    assert not list(reader.record.parent.glob('decoder-tree-*.json'))
    for path in (reader.base, reader.base / 'python.exe'):
        assert not path.exists() or not any(has_entry(path, sid) for sid in (reader.sid, *sids))


def damaged_record(reader):
    reader.record.write_bytes(reader.record.read_bytes()[:200])


def lost_record(reader):
    reader.record.unlink()


def lost_control_folder(reader):
    shutil.rmtree(Path(os.environ['LOCALAPPDATA']) / 'DaecoreControl')


def rebuilt_runtimes(reader):
    shutil.rmtree(reader.home / 'runtime')
    for path in (reader.kept, reader.root):
        runtime(reader.home, path.name.removeprefix('daecore-'))


def deleted_old_runtime(reader):
    shutil.rmtree(reader.kept)


def replaced_python(reader):
    program = (reader.base / 'python.exe').read_bytes()
    shutil.rmtree(reader.base)
    reader.base.mkdir()
    (reader.base / 'python.exe').write_bytes(program)


def restored_home(reader):
    copy = reader.home.with_name('backup')
    shutil.copytree(reader.home, copy)
    shutil.rmtree(reader.home)
    copy.rename(reader.home)


def moved_home(reader):
    moved = reader.home.with_name('moved')
    reader.home.rename(moved)
    reader.move_to(moved)


def deleted_storage(reader):
    shutil.rmtree(reader.storage.parent)


def deleted_registry_key(reader):
    storage = r'HKCU\Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Storage'
    subprocess.run(['reg', 'delete', f'{storage}\\{reader.name}', '/f'], check=True, capture_output=True)


def unlisted_profile(reader):
    """Windows no longer lists the profile, and a folder with an old file stands in its place."""
    windows_launcher.delete_decoder_profile(reader.name)
    reader.storage.mkdir(parents=True)
    (reader.storage / 'old.txt').write_text('left')


def stopped_removal(reader):
    stopped = state(reader.owner) | {'phase': 'removing'}
    reader.record.write_bytes(json.dumps(stopped).encode())


def finished_removal(reader):
    """An uninstall that stopped after its reader step leaves the runtime with its private copy."""
    reader.owner.uninstall()


REPAIRED = [damaged_record, lost_record, lost_control_folder, rebuilt_runtimes, replaced_python, restored_home, moved_home,
            deleted_storage, deleted_registry_key, unlisted_profile, stopped_removal, finished_removal]


def name_of(change):
    return change.__name__


@pytest.fixture
def reader(installs, monkeypatch):
    with installs() as (owner, name, _):
        monkeypatch.setenv('DAECORE_HOME', str(owner.home))
        yield Reader(owner, name)


@pytest.mark.parametrize('change', [*REPAIRED, deleted_old_runtime], ids=name_of)
def test_a_start_sets_the_reader_up_again_and_an_uninstall_leaves_nothing(reader, change):
    change(reader)
    if change not in (deleted_old_runtime, deleted_storage, deleted_registry_key, unlisted_profile):
        # A command repairs nothing, so it does not read before a start has.
        with pytest.raises(OSError, match='not set up'):
            reader.owner.program(reader.root)
    assert reader.owner.select(reader.root, full=False)
    assert_ready(reader)
    # What was measured before the repair no longer counts.
    assert measured(reader) == ('held' if change is deleted_old_runtime else 'moment')
    reader.owner.uninstall()
    assert_nothing_left(reader)


def deleted_home(reader):
    shutil.rmtree(reader.home)
    reader.home.mkdir()


def deleted_python(reader):
    shutil.rmtree(reader.base)


def damaged_identity(reader):
    from daecore.security.key_material import home_id_path

    home_id_path(reader.home).write_text('{')


@pytest.mark.parametrize('relocating', [False, True], ids=['uninstall', 'move'])
@pytest.mark.parametrize('change', [*REPAIRED, deleted_old_runtime, deleted_home, deleted_python, damaged_identity],
                         ids=name_of)
def test_an_uninstall_or_a_move_needs_no_repair_first(reader, change, relocating):
    change(reader)
    reader.owner.uninstall(relocating=relocating)
    if change is unlisted_profile:  # Windows did not make this folder, so nobody but its owner deletes it.
        assert (reader.storage / 'old.txt').read_text() == 'left'
        shutil.rmtree(reader.storage.parent)
    assert_nothing_left(reader)


@pytest.mark.parametrize('relocating', [False, True], ids=['uninstall', 'move'])
def test_a_reader_taken_back_counts_as_unmeasured_and_a_move_takes_no_copy_along(reader, relocating):
    reader.owner.uninstall(relocating=relocating)
    assert measured(reader) == 'moment'
    assert PrivateCopy(reader.root).root.exists() != relocating


def test_a_runtime_kept_after_all_is_ready_again_and_only_the_recorded_retirement_counts(reader):
    place = reader.home / 'work' / ('runtime-prune-' + 'a' * 32) / 'payload' / reader.kept.name
    reader.owner.retiring(reader.kept, place)
    with pytest.raises(OSError, match='not set up'):
        reader.owner.program(reader.kept)
    with pytest.raises(OSError, match='does not name where'):
        reader.owner.retire(reader.kept, place.with_name('elsewhere'))
    assert reader.owner.select(reader.kept) and reader.owner.program(reader.kept)


def test_a_python_that_the_reader_may_not_open_is_refused_before_anything_is_recorded(installs):
    with installs() as (owner, name, _):
        root, base, _ = runtime(owner.home, '1')
        os.link(base / 'python.exe', base.parent / 'second-name.exe')
        with pytest.raises(OSError, match='hard link'):
            owner.select(root)
        assert not owner.file.exists() and not ReaderProfile(name).registered()


def test_a_home_deleted_by_hand_and_set_up_again_gets_its_own_reader(reader):
    earlier = reader.name
    shutil.rmtree(reader.home)
    reader.set_up(reader.home)
    assert reader.owner.select(reader.root)
    assert_ready(reader)
    now = state(reader.owner)['sid']
    assert now != reader.sid and not ReaderProfile(earlier).registered()
    reader.owner.uninstall()
    assert_nothing_left(reader, now)


def test_the_home_used_last_has_the_reader_unless_another_is_running(reader):
    from daecore.runtime_use import RuntimeUsePin

    first, root, before = reader.owner, reader.root, reader.record.read_bytes()
    reader.set_up(reader.home.with_name('second'))
    # A second home reads nothing until it is set up, and its uninstall leaves the first one alone.
    with pytest.raises(OSError, match='not set up'):
        reader.owner.program(reader.root)
    reader.owner.uninstall()
    reader.owner.retiring(reader.kept, reader.home / 'work' / 'elsewhere')
    with RuntimeUsePin(root, home=first.home), pytest.raises(OSError, match='is running and has the document reader'):
        reader.owner.select(reader.root)
    assert reader.record.read_bytes() == before and first.program(root)
    assert reader.owner.select(reader.root)
    assert_ready(reader)
    with pytest.raises(OSError, match='not set up'):
        first.program(root)
    assert first.select(root, full=False) and first.program(root)


@pytest.mark.parametrize('known', [True, False], ids=['listed', 'unlisted'])
def test_a_link_in_place_of_the_profiles_folder_is_refused_and_never_followed(reader, tmp_path, known):
    import _winapi

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'behind.txt').write_text('a file of the user')
    folder = reader.storage.parent
    if known:
        shutil.rmtree(folder)
    else:
        windows_launcher.delete_decoder_profile(reader.name)
    _winapi.CreateJunction(str(outside), str(folder))
    try:
        with pytest.raises(OSError, match='delete the link'):
            reader.owner.select(reader.root)
        if known:
            with pytest.raises(OSError, match='delete the link'):
                reader.owner.uninstall()
        assert [path.name for path in outside.iterdir()] == ['behind.txt']
    finally:
        folder.rmdir()
    assert reader.owner.select(reader.root)
    assert_ready(reader)


def test_a_refusal_ends_once_what_it_names_is_gone(reader):
    copy = PrivateCopy(reader.root)
    copy.root.rename(reader.root / 'aside')
    copy.root.mkdir()
    (copy.root / 'mine.txt').write_text('a file of the user')
    for refused in (lambda: reader.owner.select(reader.root), reader.owner.uninstall):
        with pytest.raises(OSError, match='move it away') as refusal:
            refused()
        assert str(refusal.value).endswith(str(copy.root))
    copy.root.rename(reader.root / 'moved away')
    assert reader.owner.select(reader.root)
    assert_ready(reader)
    copy.previous.mkdir()
    (reader.site / PrivateCopy.ENTRY).write_bytes(b'# a changed reader')
    with pytest.raises(OSError, match='move it away') as refusal:
        reader.owner.select(reader.root)
    assert str(refusal.value).endswith(str(copy.previous))
    copy.previous.rmdir()
    assert reader.owner.select(reader.root)
    assert_ready(reader)
    second_name = reader.base.parent / 'second-name.exe'
    os.link(reader.base / 'python.exe', second_name)
    for refused in (lambda: reader.owner.select(reader.root), reader.owner.uninstall):
        with pytest.raises(OSError, match='hard link') as refusal:
            refused()
        assert str(reader.base / 'python.exe') in str(refusal.value)
    second_name.unlink()
    assert reader.owner.select(reader.root)
    assert_ready(reader)


def test_an_unknown_folder_beside_a_stopped_swap_does_not_cost_the_old_copy(reader):
    copy, stopped = PrivateCopy(reader.root), state(reader.owner)
    note = stopped['runtimes'][reader.root.name]
    note.update(previous_tree=note['tree'], tree=[1, 2])
    reader.record.write_bytes(json.dumps(stopped).encode())
    copy.root.rename(copy.previous)
    copy.root.mkdir()
    with pytest.raises(OSError, match='move it away'):
        reader.owner.select(reader.root)
    copy.root.rmdir()
    assert reader.owner.select(reader.root, full=False)
    assert_ready(reader)
    assert access.identity(copy.root) == note['previous_tree'] and not copy.previous.exists()


STEPS = [(access, 'grant'), (access, 'revoke'), (copy_swap, '_move'), (RecordFile, 'write'), (RecordFile, 'remove'),
         (windows_launcher, 'create_decoder_profile'), (windows_launcher, 'delete_decoder_profile')]


@pytest.mark.parametrize('change', ['new home', 'rebuilt runtimes'])
def test_a_repair_stopped_before_any_step_is_finished_by_the_next_start(reader, monkeypatch, change):
    def disturb():
        if change == 'new home':
            shutil.rmtree(reader.home)
            reader.set_up(reader.home)
        else:
            rebuilt_runtimes(reader)

    def stopping(step, left):
        def stop(*args):
            left[0] -= 1
            if left[0] == 0:
                raise KeyboardInterrupt
            return step(*args)
        return stop

    for stop_at in range(1, 40):
        disturb()
        left = [stop_at]
        with monkeypatch.context() as patch:
            for owner, step in STEPS:
                patch.setattr(owner, step, stopping(getattr(owner, step), left))
            try:
                reader.owner.select(reader.root, full=False)
            except KeyboardInterrupt:
                pass
        if left[0] > 0:
            break
        assert reader.owner.select(reader.root, full=False)
        assert_ready(reader)
    assert stop_at > 5, 'the repair has more steps than were stopped'
    now = state(reader.owner)['sid']
    reader.owner.uninstall()
    assert_nothing_left(reader, now)


def test_a_record_with_a_wrong_path_or_value_is_never_acted_on(reader):
    def first(record):
        return next(iter(record['runtimes'].values()))

    def another_python(record):
        record['bases'] = {'C:\\Users\\someone': [1, 2]}
        for note in record['runtimes'].values():
            note['base'] = 'C:\\Users\\someone'

    healthy = reader.record.read_bytes()
    for edit in (
        lambda record: record.update(sid='S-1-15-2-1'),
        lambda record: record.update(phase='paused'),
        lambda record: record.update(access_mask=0x1F01FF),
        lambda record: record.update(installation='x'),
        lambda record: record.update(home='runtime'),
        lambda record: record['storage'].update(path='C:\\Users\\someone\\Documents'),
        lambda record: record['storage'].pop('profile_folder'),
        lambda record: record['runtimes'].update({'..\\elsewhere': first(record)}),
        lambda record: first(record).update(retiring='C:\\Users\\someone\\daecore-1'),
        lambda record: first(record).update(identity=['1', 2]),
        lambda record: first(record).pop('tree'),
        another_python,
        lambda record: record.update(bases={}),
    ):
        assert reader.owner.file.read() is not None
        wrong = json.loads(healthy)
        edit(wrong)
        reader.record.write_bytes(json.dumps(wrong).encode())
        assert reader.owner.file.read() is None, wrong
        reader.record.write_bytes(healthy)


@pytest.mark.parametrize('purge', [False, True])
def test_the_uninstall_command_finishes_when_the_home_was_deleted_and_set_up_again(
    fake_home, reader, monkeypatch, capsys, purge,
):
    from daecore import exit_codes
    from daecore.cli.commands.uninstall import cmd_uninstall
    from daecore.setup import uninstall_execution
    from tests.setup.test_uninstall import _never_stop_daemon, _uninstall_args

    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr(uninstall_execution, 'launcher_removes_runtime', lambda _: False)
    shutil.rmtree(reader.home)
    reader.set_up(reader.home)
    (reader.home / 'runtime' / 'current').write_text(str(reader.root))
    args = _uninstall_args(dry_run=False, purge=purge, confirm_purge='PURGE' if purge else None)
    assert cmd_uninstall(args) == exit_codes.OK, capsys.readouterr()
    assert not reader.root.exists()
    assert_nothing_left(reader)
