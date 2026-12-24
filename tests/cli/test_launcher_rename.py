"""The launcher waiting outside the home renames it when the runtime hands the move over."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import _daecore_entry as entry
from daecore import home_pointer
from daecore.daemon.relocation import coordinator, mover, planning
from daecore.relay_support import environment, home_location, identity
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='only the Windows launcher waits for the runtime')


def _handed_over(tmp_path, monkeypatch):
    """A home whose runtime prepared a same-drive move and handed it to the launcher."""
    source = tmp_path / 'source-home'
    runtime = make_runtime_target(source, 'daecore-1.0.0')
    with (runtime / 'pyvenv.cfg').open('a') as settings:
        settings.write('relocatable = true\n')
    (runtime.parent / 'current').write_text(str(runtime))
    home_pointer.record_home(source)
    target = tmp_path / 'moved' / 'daecore'
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    with monkeypatch.context() as inside:
        inside.setattr(sys, 'prefix', str(runtime))
        inside.setattr(environment, 'handoff_value',
                       lambda name, *, consume=False: '1' if name == environment.LAUNCHER_RENAMES else None)
        with pytest.raises(mover.HandedToLauncher) as handed:
            coordinator.relocate_home(planning.plan_relocate_home(source, target))
    return source, target, handed.value.journal_id


def test_the_launcher_renames_the_home_and_starts_the_runtime_again_to_report(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    runs = []

    def run(argv, **options):
        runs.append((argv, options.get('env', {})))
        return SimpleNamespace(returncode=entry.RENAME_HOME_EXIT if len(runs) == 1 else 0)

    monkeypatch.setattr(entry, 'runtime_run', run)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit) as finished:
        entry.main()

    assert finished.value.code == 0
    assert not source.exists() and target.is_dir()
    assert home_pointer.moved_by(journal) == target
    # The second run starts from the runtime at the new name, although its selector still names the old one.
    (first, _), (second, environment_after) = runs
    assert first[0].startswith(str(source)) and second[0].startswith(str(target))
    assert second[-3:] == ['relocate', str(target), '--yes']
    assert json.loads(environment_after['DAECORE_RENAME_OUTCOME']) == {'journal': journal, 'renamed': True,
                                                                        'reason': None}
    assert 'started' in json.loads(environment_after['DAECORE_SCREEN'])


def test_the_launcher_shows_a_row_while_it_waits_to_rename(tmp_path, monkeypatch):
    """Another operation can hold the lock for up to 30 seconds, and the runtime's own row has gone by then."""
    _source, target, _journal = _handed_over(tmp_path, monkeypatch)
    rows, during = [], []
    enter, leave, rename = entry.Loader.__enter__, entry.Loader.__exit__, entry.rename_by_note
    monkeypatch.setattr(entry.Loader, '__enter__', lambda self: rows.append(self.label) or enter(self))
    monkeypatch.setattr(entry.Loader, '__exit__', lambda self, *error: rows.clear() or leave(self, *error))
    monkeypatch.setattr(entry, 'rename_by_note', lambda note: during.extend(rows) or rename(note))
    statuses = [entry.RENAME_HOME_EXIT, 0]
    monkeypatch.setattr(entry, 'runtime_run', lambda _argv, **_options: SimpleNamespace(returncode=statuses.pop(0)))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit):
        entry.main()

    assert during == ["Moving Daecore's folder"] and rows == []


def test_a_rename_the_launcher_refuses_starts_the_runtime_again_at_the_old_home(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    target.mkdir()  # Something took the new name while Daecore was stopping.
    runs = []

    def run(argv, **options):
        runs.append((argv, options.get('env', {})))
        return SimpleNamespace(returncode=entry.RENAME_HOME_EXIT if len(runs) == 1 else 0)

    monkeypatch.setattr(entry, 'runtime_run', run)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit):
        entry.main()

    assert source.is_dir() and home_location.read_home_pointer() == source
    outcome = json.loads(runs[1][1]['DAECORE_RENAME_OUTCOME'])
    assert (outcome['journal'], outcome['renamed']) == (journal, False) and 'already exists' in outcome['reason']
    assert runs[1][0][0].startswith(str(source))


def test_recovery_waits_while_the_launcher_holds_the_lock(tmp_path, monkeypatch):
    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.relay_support.home_rename import held_lifecycle_lock

    source, _target, _journal = _handed_over(tmp_path, monkeypatch)
    with held_lifecycle_lock():
        blocked = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert blocked.state is AutomaticRecoveryState.BLOCKED, blocked
    assert attempt_automatic_maintenance_recovery(restart_daemon=False).recovered
    assert home_location.daecore_home() == source


@pytest.mark.parametrize('undone', ['before-reading', 'before-locking'])
def test_a_move_recovery_undid_first_is_not_renamed(tmp_path, monkeypatch, capsys, undone):
    """Recovery may run between the runtime's exit and the launcher's lock; the note it removes stops the rename."""
    import contextlib

    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery

    source, target, journal = _handed_over(tmp_path, monkeypatch)
    runs = []

    def run(argv, **options):
        runs.append((argv, options.get('env', {})))
        if len(runs) == 1 and undone == 'before-reading':
            assert attempt_automatic_maintenance_recovery(restart_daemon=False).recovered
        return SimpleNamespace(returncode=entry.RENAME_HOME_EXIT if len(runs) == 1 else 0)

    real_lock = entry.held_lifecycle_lock

    @contextlib.contextmanager
    def recovery_first():
        if undone == 'before-locking':
            assert attempt_automatic_maintenance_recovery(restart_daemon=False).recovered
        with real_lock():
            yield

    monkeypatch.setattr(entry, 'runtime_run', run)
    monkeypatch.setattr(entry, 'held_lifecycle_lock', recovery_first)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])
    with pytest.raises(SystemExit) as finished:
        entry.main()

    assert source.is_dir() and not target.exists()
    if undone == 'before-reading':
        assert finished.value.code == 1 and len(runs) == 1
        assert 'the move was undone before its folder could be renamed' in capsys.readouterr().err
        return
    outcome = json.loads(runs[1][1]['DAECORE_RENAME_OUTCOME'])
    assert (outcome['journal'], outcome['renamed']) == (journal, False) and 'undid the move' in outcome['reason']


def test_the_next_launcher_start_records_a_rename_that_stopped_before_its_record(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    source.rename(target)  # The launcher renamed the folder and was stopped before it recorded it.
    runs = []
    monkeypatch.setattr(entry, 'runtime_run', lambda argv, **options: runs.append(argv) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])

    with pytest.raises(SystemExit):
        entry.main()

    assert home_pointer.moved_by(journal) == target
    assert runs and runs[0][0].startswith(str(target)), 'the command did not start from the moved home'
    assert not source.exists()


@pytest.mark.parametrize(('verb', 'offered'), [('relocate', True), ('status', False)])
def test_the_launcher_offers_to_rename_only_for_a_move(tmp_path, monkeypatch, verb, offered):
    home = tmp_path / 'home'
    runtime = make_runtime_target(home, 'daecore-1.0.0')
    (runtime.parent / 'current').write_text(str(runtime))
    home_pointer.record_home(home)
    environments = []
    monkeypatch.setattr(entry, 'runtime_run',
                        lambda argv, **options: environments.append(options['env']) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(sys, 'argv', ['daecore', verb])

    with pytest.raises(SystemExit):
        entry.main()

    assert (environments[0].get('DAECORE_LAUNCHER_RENAMES') == '1') is offered
