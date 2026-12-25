"""A runtime inside the home hands the rename to the launcher waiting outside it, and reports after."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import home_pointer
from daecore.daemon.relocation import coordinator, last_move, mover, planning
from daecore.daemon.relocation import copy as relocation_copy
from daecore.daemon.relocation.copy import (
    read_relocation_record,
    relocation_record_path,
    relocation_work_home,
)
from daecore.operation_files.work_area import WorkArea
from daecore.relay_support import environment, home_location, identity
from daecore.relay_support.home_rename import (
    encode_rename_note,
    read_rename_note,
    rename_by_note,
    rename_note_path,
    staged_pointer_path,
)
from tests._helpers.work_records import held_until_found_busy


def _launcher_waits(monkeypatch, *, outcome: dict | None = None) -> None:
    """The hand-offs a waiting launcher gives the runtime it starts."""
    given = {environment.LAUNCHER_RENAMES: '1'}
    if outcome is not None:
        given[environment.RENAME_OUTCOME] = json.dumps(outcome)
    monkeypatch.setattr(environment, 'handoff_value', lambda name, *, consume=False: given.get(name))


def _home(tmp_path, monkeypatch) -> Path:
    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    home_pointer.record_home(source)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    # This program runs from inside the home, as an installed runtime does.
    monkeypatch.setattr(sys, 'prefix', str(source / 'runtime' / 'daecore-test'))
    return source


def _handed_over(tmp_path, monkeypatch) -> tuple[Path, Path, str]:
    source = _home(tmp_path, monkeypatch)
    target = tmp_path / 'moved' / 'daecore'
    _launcher_waits(monkeypatch)
    plan = planning.plan_relocate_home(source, target)
    assert (plan.allowed, plan.method, plan.by_launcher) == (True, 'rename', True), plan.reason
    with pytest.raises(mover.HandedToLauncher) as handed:
        coordinator.relocate_home(plan)
    return source, target, handed.value.journal_id


def _recover() -> None:
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery

    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert recovered.recovered, recovered.reason


def _renamed(tmp_path, monkeypatch) -> tuple[Path, str]:
    """A move the launcher renamed and recovery finished, as the run that reports it finds it."""
    from daecore.daemon import maintenance_client

    _source, target, journal = _handed_over(tmp_path, monkeypatch)
    assert rename_by_note(read_rename_note()) is None
    _recover()
    _launcher_waits(monkeypatch, outcome={'journal': journal, 'renamed': True, 'reason': None})
    monkeypatch.setattr(maintenance_client, 'daemon_service_was_running', lambda: False)
    return target, journal


def _barrier_armed() -> bool:
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest

    return read_maintenance_manifest() is not None


def test_a_note_reads_back_only_as_sealed(tmp_path):
    fields = dict(journal='a' * 32, source=tmp_path / 's', target=tmp_path / 't', source_identity=[1, 2],
                  runtimes=[tmp_path / 's' / 'runtime' / 'daecore-x'], pointer_sha256='b' * 64)
    rename_note_path().parent.mkdir(parents=True, exist_ok=True)
    rename_note_path().write_bytes(encode_rename_note(**fields))
    note = read_rename_note()
    assert (note['journal'], note['source'], note['source_identity']) == ('a' * 32, str(tmp_path / 's'), [1, 2])
    tampered = json.loads(rename_note_path().read_bytes())
    tampered['target'] = str(tmp_path / 'elsewhere')
    rename_note_path().write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='damaged'):
        read_rename_note()


def test_a_runtime_inside_the_home_prepares_the_rename_and_hands_it_over(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)

    # Nothing moved: the home is whole at its old name, still recorded, and closed for the launcher.
    assert (source / 'operator-note').read_bytes() == b'preserve' and not target.exists()
    assert target.parent.is_dir()
    assert home_location.read_home_pointer() == source
    assert _barrier_armed()
    note = read_rename_note()
    assert (note['journal'], Path(note['source']), Path(note['target'])) == (journal, source, target)
    staged = staged_pointer_path(journal).read_bytes()
    assert hashlib.sha256(staged).hexdigest() == note['pointer_sha256']
    assert home_location.decode_home_pointer(staged) == target
    record = read_relocation_record(journal)
    assert (record['method'], record['service_was_running']) == ('rename', False)


def test_the_launcher_renames_and_recovery_finishes_the_move(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    before = source.lstat()

    assert rename_by_note(read_rename_note()) is None

    assert not source.exists() and (target / 'operator-note').read_bytes() == b'preserve'
    assert (target.lstat().st_dev, target.lstat().st_ino) == (before.st_dev, before.st_ino)
    assert home_pointer.moved_by(journal) == target
    # The run the launcher starts next is admitted only after recovery finishes the move there.
    _recover()
    assert not _barrier_armed()
    assert read_relocation_record(journal)['phase'] == 'activated'
    assert not rename_note_path().exists() and not staged_pointer_path(journal).exists()


@pytest.mark.parametrize('obstacle', ['target', 'pointer', 'source'])
def test_a_rename_the_launcher_refuses_changes_nothing_and_recovery_undoes_the_move(tmp_path, monkeypatch, obstacle):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    if obstacle == 'target':
        target.mkdir()
    elif obstacle == 'pointer':
        home_pointer.record_home(tmp_path / 'another-home')
    else:
        # Another folder now has the old name; the one the move prepared is kept aside.
        source.rename(tmp_path / 'prepared')
        source.mkdir()

    reason = rename_by_note(read_rename_note())

    assert reason is not None
    assert home_location.read_home_pointer() != target and not (target / 'operator-note').exists()
    if obstacle != 'target':
        return  # Another installation was recorded, or the folder replaced: recovering those is not this test's.
    assert (source / 'operator-note').read_bytes() == b'preserve'
    assert home_location.read_home_pointer() == source
    _recover()
    assert read_relocation_record(journal)['phase'] == 'rolled-back'
    assert not rename_note_path().exists() and not staged_pointer_path(journal).exists()
    assert home_location.daecore_home() == source


def test_a_launcher_that_never_renames_leaves_a_move_recovery_undoes(tmp_path, monkeypatch):
    """The runtime exited after the note, and no launcher acted: the next command undoes the move."""
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    _recover()
    assert home_location.daecore_home() == source and not target.exists()
    assert (source / 'operator-note').read_bytes() == b'preserve'
    assert not rename_note_path().exists() and not staged_pointer_path(journal).exists()


def _args(target, **flags):
    return SimpleNamespace(**{'path': str(target), 'to': None, 'dry_run': False, 'yes': True, 'json': False,
                              **flags})


@pytest.mark.parametrize('as_json', [False, True])
def test_the_first_run_hands_over_without_a_verdict_or_a_document(tmp_path, monkeypatch, capsys, as_json):
    from daecore.cli.commands import relocate as relocate_command

    source = _home(tmp_path, monkeypatch)
    _launcher_waits(monkeypatch)

    code = relocate_command.cmd_relocate_home(_args(tmp_path / 'moved', json=as_json))

    assert code == environment.RENAME_HOME_EXIT
    out = capsys.readouterr().out
    assert 'Complete' not in out and 'Failed' not in out and '{' not in out
    assert read_rename_note() is not None and home_location.read_home_pointer() == source


@pytest.mark.parametrize('was_running', [False, True])
def test_the_run_after_the_rename_reports_the_move(tmp_path, monkeypatch, capsys, was_running):
    """It finds the move finished and names the service's state; a service that should run and does not fails it."""
    from daecore.cli.commands import relocate as relocate_command
    from daecore.daemon import fence as fence_module
    from daecore.daemon import maintenance_client
    from daecore.daemon.maintenance_client import DaemonStopResult

    if was_running:
        monkeypatch.setattr(fence_module, 'daemon_service_was_running', lambda: True)
        monkeypatch.setattr(fence_module, 'quiesce_and_stop_daemon',
                            lambda _intent, *, timeout_sec: DaemonStopResult(True, 'stopped'))
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    assert read_relocation_record(journal)['service_was_running'] is was_running
    assert rename_by_note(read_rename_note()) is None
    _recover()
    _launcher_waits(monkeypatch, outcome={'journal': journal, 'renamed': True, 'reason': None})
    monkeypatch.setattr(maintenance_client, 'daemon_service_was_running', lambda: False)

    code = relocate_command.cmd_relocate_home(_args(target))

    out = capsys.readouterr().out
    assert f'Storage — moved to {target} by renaming the folder' in out
    assert 'Old copy — none: the folder itself moved' in out
    if was_running:
        assert code == 1 and 'Service — did not start at the new folder' in out
    else:
        assert code == 0 and 'Service — starts when an agent app needs it' in out


@pytest.mark.parametrize('as_json', [False, True])
def test_the_run_after_the_rename_waits_while_cleanup_holds_the_moves_record(tmp_path, monkeypatch, capsys, as_json):
    """The service cleans up as it starts, just when this run reads the record; the move must not read as failed."""
    from daecore.cli.commands import relocate as relocate_command

    target, journal = _renamed(tmp_path, monkeypatch)
    area = WorkArea(relocation_work_home())

    with held_until_found_busy(monkeypatch, area, relocation_record_path(journal)) as busy:
        code = relocate_command.cmd_relocate_home(_args(target, json=as_json))

    out = capsys.readouterr().out
    assert len(busy) == 1 and code == 0
    assert json.loads(out)['storage'] == 'moved' if as_json else f'Storage — moved to {target}' in out


@pytest.mark.parametrize('as_json', [False, True])
def test_a_finished_rename_reads_as_moved_even_when_its_record_cannot_be_read(tmp_path, monkeypatch, capsys, as_json):
    """The saved location names the move, so the folder it is in now is known; the one it left is not."""
    from daecore.cli.commands import relocate as relocate_command

    target, journal = _renamed(tmp_path, monkeypatch)
    for reader in (relocation_copy, last_move):
        monkeypatch.setattr(reader, 'RECORD_WAIT_SEC', 0.05)
    monkeypatch.setattr(last_move, 'old_folder', lambda: pytest.fail('a rename leaves no folder to look for'))

    with WorkArea(relocation_work_home()).open(relocation_record_path(journal), timeout=0):
        code = relocate_command.cmd_relocate_home(_args(target, json=as_json))

    captured = capsys.readouterr()
    assert code == 1 and 'still runs from its old folder' not in captured.out + captured.err
    if as_json:
        reported = json.loads(captured.out)
        assert (reported['storage'], reported['source'], reported['target']) == ('moved', None, str(target))
        assert (reported['method'], reported['old_copy'], reported['plan']['source']) == ('rename', None, None)
        assert 'could not be read' in reported['detail']
    else:
        assert 'Moved, but Daecore is not running' in captured.out and 'the folder itself moved' in captured.out


def test_the_run_after_a_refused_rename_copies_and_says_why(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import relocate as relocate_command

    source, target, journal = _handed_over(tmp_path, monkeypatch)
    target.mkdir()
    reason = rename_by_note(read_rename_note())
    target.rmdir()
    _recover()
    _launcher_waits(monkeypatch, outcome={'journal': journal, 'renamed': False, 'reason': reason})

    code = relocate_command.cmd_relocate_home(_args(target, json=True))

    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    assert (payload['storage'], payload['method'], payload['rename_refused']) == ('moved', 'copy', reason)
    assert home_location.daecore_home() == target
    assert (target / 'operator-note').read_bytes() == b'preserve'


def test_any_command_records_a_rename_that_stopped_before_its_record(tmp_path, monkeypatch):
    """A run from a source checkout has no launcher, so the command's own entry finishes the record."""
    from daecore.cli.entry import main

    source, target, journal = _handed_over(tmp_path, monkeypatch)
    source.rename(target)  # Renamed, and stopped before the staged record was put in place.
    monkeypatch.setattr(sys, 'argv', ['daecore', '--version'])

    with pytest.raises(SystemExit):
        main()

    assert home_pointer.moved_by(journal) == target and not source.exists()
