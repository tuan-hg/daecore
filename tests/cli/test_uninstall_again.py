"""An uninstall after one that stopped: it says so, asks before it deletes, and can always finish."""
from __future__ import annotations

import json
import os

import pytest

from daecore.daemon.uninstall_barrier import inspect_uninstall_transaction
from daecore.daemon.uninstall_transaction import (
    read_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.setup.uninstall_types import UninstallItem
from tests._helpers.uninstalling import (
    PLAIN,
    PURGE,
    memories,
    remember_one_thing,
    run,
    stop_after_deleting,
    stop_at_step,
)

_PREVIEW = ('uninstall', '--dry-run')


@pytest.fixture
def home(checked_daecore_home, monkeypatch):
    from daecore.daemon import activation

    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: True)
    remember_one_thing(checked_daecore_home)
    return checked_daecore_home


def _files(home) -> list[str]:
    return sorted(str(path.relative_to(home)) for path in home.rglob('*') if 'daemon_events' not in path.name)


# --- memory ----------------------------------------------------------------------------------


@pytest.mark.parametrize('step', ['daemon-stopped', 'host-unwired', 'home-reduced'])
def test_a_plain_uninstall_keeps_the_memory_that_a_stopped_purge_left(home, monkeypatch, capsys, step):
    stop_at_step(monkeypatch, step, PURGE)

    assert run(monkeypatch, *PLAIN) == 0

    shown = capsys.readouterr().out
    assert 'An earlier purge did not finish — your memory is still complete, so this plan keeps it' in shown
    assert 'your memory: 1 record' in shown and 'Memory kept' in shown
    assert memories(home) == 1
    assert read_uninstall_transaction().disposition == 'uninstalled'


@pytest.mark.parametrize('deleted', ['store.enc', 'a-first-name', 'default'])
def test_a_plain_uninstall_names_the_purge_that_already_deleted_memory(home, monkeypatch, capsys, deleted):
    # The memory file goes before its neighbours, in whatever order the folder lists them.
    (home / 'projects' / 'default' / 'a-first-name').touch()
    stop_after_deleting(monkeypatch, deleted, PURGE)
    capsys.readouterr()
    before = _files(home)

    for arguments in (PLAIN, _PREVIEW):
        assert run(monkeypatch, *arguments) == 1
        shown = capsys.readouterr().out
        assert 'An earlier purge already deleted memory' in shown and 'fix: daecore uninstall --purge\n' in shown
        assert 'Memory kept' not in shown
    assert _files(home) == before

    assert run(monkeypatch, *PURGE) == 0
    assert not home.exists() and read_uninstall_transaction().disposition == 'purged'


@pytest.mark.parametrize('deleted', [
    'store.enc', 'default', 'erasure.enc', 'bootstrap.lock', 'home-id.json', '.keystore', 'projects'])
def test_a_purge_finishes_wherever_an_earlier_one_died(home, monkeypatch, deleted):
    (home / 'erasure.enc').touch()
    # Disks list a folder in any order. Among this many neighbours, the identity is hardly ever last by chance.
    for number in range(20):
        (home / '.keystore' / f'neighbour-{number}').touch()
    (home / '.keystore' / 'neighbour-folder').mkdir()
    stop_after_deleting(monkeypatch, deleted, PURGE)

    assert run(monkeypatch, *PURGE) == 0

    assert not home.exists() and read_uninstall_transaction().disposition == 'purged'


# --- the question comes first ------------------------------------------------------------------


def test_a_no_leaves_everything_as_the_stopped_uninstall_left_it(home, monkeypatch, capsys):
    stop_at_step(monkeypatch, 'daemon-stopped', PLAIN)
    before, record = _files(home), read_uninstall_transaction()
    capsys.readouterr()

    assert run(monkeypatch, 'uninstall') == 1  # nobody is there to answer

    assert _files(home) == before and read_uninstall_transaction() == record
    shown = capsys.readouterr().out
    assert 'An earlier uninstall did not finish — this plan removes what it left' in shown
    assert 'Nothing more was removed; the earlier uninstall is still unfinished' in shown


def test_a_record_that_changes_after_the_review_stops_the_uninstall(home, monkeypatch, capsys):
    """Another uninstall ran between the review and the locks: its record is not replaced unseen."""
    from daecore.daemon.uninstall_transaction import fail_uninstall_transaction
    from daecore.setup import uninstall_execution

    stop_at_step(monkeypatch, 'daemon-stopped', PLAIN)
    execute = uninstall_execution.run_approved_uninstall

    def meanwhile(*args, **options):
        fail_uninstall_transaction(read_uninstall_transaction().transaction_id, reason='another attempt')
        return execute(*args, **options)

    monkeypatch.setattr(uninstall_execution, 'run_approved_uninstall', meanwhile)

    assert run(monkeypatch, *PLAIN) == 1

    assert 'Another uninstall ran meanwhile' in capsys.readouterr().err
    assert (home / 'models').exists() and read_uninstall_transaction().last_error == 'another attempt'


# --- a record nobody can follow, or that is not about this home ---------------------------------


def _truncate(path):
    path.write_bytes(path.read_bytes()[:200])


def _write_another_version(path):
    path.write_text(json.dumps({**json.loads(path.read_bytes()), 'schema_version': 99}), encoding='utf-8')


@pytest.mark.parametrize('damage', [_truncate, _write_another_version])
def test_an_uninstall_starts_over_from_a_damaged_record(home, monkeypatch, capsys, damage):
    stop_at_step(monkeypatch, 'daemon-stopped', PLAIN)
    damage(uninstall_journal_path())
    damaged = uninstall_journal_path().read_bytes()

    assert run(monkeypatch, *_PREVIEW) == 0
    assert uninstall_journal_path().read_bytes() == damaged
    assert run(monkeypatch, *PLAIN) == 0

    assert capsys.readouterr().out.count('The record of an earlier uninstall is damaged') == 2
    assert memories(home) == 1 and not (home / 'models').exists()
    assert read_uninstall_transaction().disposition == 'uninstalled'


def test_a_record_this_account_cannot_read_is_never_replaced(home, monkeypatch, capsys):
    from daecore import private_files

    stop_at_step(monkeypatch, 'daemon-stopped', PLAIN)
    path, read = uninstall_journal_path(), private_files.read_control_bytes
    record, before = path.read_bytes(), _files(home)

    def denied(target, **options):
        if target == path:
            raise PermissionError(13, 'Access is denied', str(target))
        return read(target, **options)

    monkeypatch.setattr(private_files, 'read_control_bytes', denied)
    capsys.readouterr()

    assert run(monkeypatch, *PLAIN) == 1

    shown = capsys.readouterr().out
    assert 'The uninstall record cannot be read' in shown and 'restore your access to' in shown
    assert path.read_bytes() == record and _files(home) == before


def test_a_record_of_another_home_names_that_home(home, monkeypatch, capsys, tmp_path):
    stop_at_step(monkeypatch, 'daemon-stopped', PLAIN)
    other = tmp_path / 'another-home'
    other.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(other))
    record = read_uninstall_transaction()

    assert run(monkeypatch, *PLAIN) == 1

    assert f'fix: run the command with DAECORE_HOME set to {home.resolve()}' in ' '.join(capsys.readouterr().out.split())
    assert read_uninstall_transaction() == record and (home / 'models').exists()


# --- what only the record still knows ----------------------------------------------------------


@pytest.mark.parametrize('still_listed', [False, True], ids=['only-in-the-record', 'in-both'])
def test_an_agent_file_that_the_record_names_is_unwired_once(home, monkeypatch, capsys, tmp_path, still_listed):
    from daecore.setup import uninstall

    target = tmp_path / 'AGENTS.md'
    target.write_text('# Mine\n\n<!-- daecore-setup:begin section=daecore-continuity -->\nmanaged\n'
                      '<!-- daecore-setup:end section=daecore-continuity -->\n', encoding='utf-8')
    item = UninstallItem(target, 'markdown-remove-section', md_section='daecore-continuity')
    with monkeypatch.context() as patched:
        patched.setattr(uninstall, 'build_uninstall_plan', lambda: [item])
        stop_at_step(patched, 'daemon-stopped', PLAIN)
    target.write_text(target.read_text(encoding='utf-8') + '\nadded later\n', encoding='utf-8')
    # Setup's own list of the files it wrote goes with the home.
    monkeypatch.setattr(uninstall, 'build_uninstall_plan', lambda: [item] if still_listed else [])
    capsys.readouterr()

    assert run(monkeypatch, *PLAIN) == 0

    assert "Daecore's connection, from 1 file\n" in capsys.readouterr().out
    left = target.read_text(encoding='utf-8')
    assert 'managed' not in left and '# Mine' in left and 'added later' in left


# --- stopping by Ctrl-C ------------------------------------------------------------------------


def test_ctrl_c_before_anything_is_removed_leaves_daecore_usable(home, monkeypatch, capsys):
    from daecore.daemon import activation

    def interrupted():
        raise KeyboardInterrupt

    before = _files(home)
    monkeypatch.setattr(activation, 'request_daemon_stop', interrupted)

    assert run(monkeypatch, *PURGE) == 130

    assert 'Cancelled' in (shown := capsys.readouterr().out) and 'othing was removed' in shown
    assert inspect_uninstall_transaction().spawn_allowed and _files(home) == before


@pytest.mark.parametrize(('arguments', 'advice'), [
    (PLAIN, '`daecore uninstall` shows what is left and finishes it'),
    (PURGE, '`daecore uninstall --purge` finishes it, and `daecore uninstall` keeps your memory'),
])
def test_ctrl_c_later_says_how_to_go_on(home, monkeypatch, capsys, arguments, advice):
    assert stop_at_step(monkeypatch, 'host-unwired', arguments, KeyboardInterrupt) == 130

    assert advice in ' '.join(capsys.readouterr().out.split())
    assert read_uninstall_transaction().unfinished


def test_a_second_attempt_that_removes_nothing_keeps_the_first_one_unfinished(home, monkeypatch):
    """What the first attempt removed stays removed, so the block must stay as well."""
    from daecore.daemon import activation

    stop_at_step(monkeypatch, 'host-unwired', PLAIN)
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: (_ for _ in ()).throw(OSError('the service hangs')))

    assert run(monkeypatch, *PLAIN) == 1

    assert not inspect_uninstall_transaction().spawn_allowed


# --- another change to the installation is running ------------------------------------------------


def test_a_busy_installation_is_named_in_words(home, monkeypatch, capsys):
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

    with acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='update').lease:
        assert run(monkeypatch, *PLAIN) == 1

    shown = capsys.readouterr().err
    assert 'Uninstall cannot start now — update is still running' in shown and '{' not in shown
    assert (home / 'models').exists() and inspect_uninstall_transaction().spawn_allowed


# --- the advice works --------------------------------------------------------------------------


@pytest.mark.parametrize('damage', [None, _truncate], ids=['stopped', 'damaged'])
def test_every_command_names_commands_that_work(home, monkeypatch, capsys, damage):
    stop_at_step(monkeypatch, 'daemon-stopped', PURGE)
    if damage is not None:
        damage(uninstall_journal_path())
    record = uninstall_journal_path().read_bytes()
    capsys.readouterr()

    for command in (['sync'], ['restart'], ['setup', '--yes'], ['doctor'], ['serve']):
        assert run(monkeypatch, *command) != 0, command
        shown = capsys.readouterr()
        assert '`daecore uninstall`' in shown.out + shown.err, command
        assert uninstall_journal_path().read_bytes() == record, command
    assert run(monkeypatch, *_PREVIEW) == 0
    assert run(monkeypatch, *PLAIN) == 0
    assert memories(home) == 1 and not (home / 'index.db.gen-0001').exists()
    assert os.path.exists(home / 'orphaned.json')
