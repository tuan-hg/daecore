"""Selecting a new runtime on an install that has none selected."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import __version__, entry
from daecore.daemon import candidate_checks, handover_steps, release_notices, runtime
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import state as update_state
from daecore.paths import home
from daecore.setup import uninstall_execution
from tests._helpers.runtime_targets import make_runtime_target, site_packages


@pytest.fixture
def built(monkeypatch):
    target = make_runtime_target(home())
    (site_packages(target) / 'daecore' / 'relay.py').write_text('# installed relay\n')
    monkeypatch.setattr(sys, 'prefix', str(target))
    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', lambda _target: None)
    return target


def test_a_published_runtime_becomes_current(built):
    handover_steps.activate()
    assert runtime.current_target() == built.resolve()
    state = update_state.read_update_state()
    assert (state.source_kind, state.installed_version, state.source_path) == ('published', __version__, None)
    assert state.runtime_target == str(built.resolve())


def test_a_runtime_built_from_a_tree_records_that_tree(built, monkeypatch):
    monkeypatch.setattr(release_notices, 'committed_revision', lambda _path: 'r' * 40)
    handover_steps.activate('C:/tree', 'abc')
    state = update_state.read_update_state()
    assert (state.source_kind, state.source_path, state.source_hash) == ('local', 'C:/tree', 'abc')
    assert state.source_revision == 'r' * 40


def test_a_runtime_that_cannot_serve_changes_nothing(built, monkeypatch, capsys):
    def refuse(_target):
        raise RuntimeError('the candidate cannot open this home')

    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', refuse)
    assert entry.main(['activate']) == 1
    assert 'cannot open this home' in capsys.readouterr().err
    assert runtime.current_target() is None and update_state.read_update_state() is None


@pytest.mark.parametrize(('runtime_left', 'removed'), [(False, True), (True, False)])
def test_a_purge_gives_up_the_managed_python_unless_the_launcher_still_will(monkeypatch, runtime_left, removed):
    import _daecore_entry as entry

    calls = []
    monkeypatch.setattr(entry, 'remove_managed_python', calls.append)
    monkeypatch.setattr(uninstall_execution, 'remove_lock_files_after_purge', lambda **_kwargs: None)
    uninstall_execution.finish_purge(runtime_left=runtime_left)
    # The Python this process runs on; it removes only a managed one.
    assert calls == ([Path(sys.base_prefix)] if removed else [])


@pytest.mark.parametrize('runtime_left', [False, True])
def test_a_purge_forgets_where_the_purged_home_was_once_the_home_is_gone(monkeypatch, tmp_path, runtime_left):
    """A later setup starts at the default folder, and this process must not start writing there.

    While the launcher still has the runtime to remove, the record stays: if that removal fails,
    the next ``daecore uninstall`` must find this home again.
    """
    import _daecore_entry as entry
    from daecore import home_pointer, paths
    from daecore.relay_support import home_location

    purged = tmp_path / 'chosen'
    home_pointer.record_home(purged)
    monkeypatch.delenv('DAECORE_HOME', raising=False)
    monkeypatch.setattr(entry, 'remove_managed_python', lambda _ran_on: None)
    monkeypatch.setattr(uninstall_execution, 'remove_lock_files_after_purge', lambda **_kwargs: None)

    uninstall_execution.finish_purge(runtime_left=runtime_left)

    assert home_location.read_home_pointer() == (purged if runtime_left else None)
    assert paths.home() == purged


def test_a_purge_warns_about_a_private_python_it_could_not_finish_removing(monkeypatch):
    import _daecore_entry as entry

    notices = []
    monkeypatch.setattr(entry, 'remove_managed_python', lambda _ran_on: 'files a program still uses remain in X')
    monkeypatch.setattr(uninstall_execution, 'remove_lock_files_after_purge', lambda **_kwargs: None)
    uninstall_execution.finish_purge(runtime_left=False, on_notice=notices.append)
    assert [(notice.level, notice.label) for notice in notices] == [
        ('now', 'Deleting the program files'), ('warn', 'Private installation files remain')]


def test_finishing_an_update_with_nothing_interrupted_is_quiet(monkeypatch, capsys):
    monkeypatch.setattr(update_dispatch, 'recover_pending', lambda: None)
    assert entry.main(['finish-update']) == 0
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize(('status', 'pending', 'code'), [
    ('committed', False, 0), ('failed-restored', False, 0), ('failed', False, 0), ('restoration-failed', True, 1),
])
def test_finishing_an_update_reports_how_it_ended(monkeypatch, capsys, status, pending, code):
    """Only an update still pending fails the step; one recovery closed unchanged names how to retry."""
    from daecore.daemon.update import journal as update_journal

    if pending:
        update_journal.active_path().parent.mkdir(parents=True, exist_ok=True)
        update_journal.active_path().write_text('{}', encoding='utf-8')
    outcome = SimpleNamespace(status=status, detail='the recorded outcome', repair='daecore update')
    monkeypatch.setattr(update_dispatch, 'recover_pending', lambda: outcome)
    assert entry.main(['finish-update']) == code
    captured = capsys.readouterr()
    assert 'the recorded outcome' in (captured.err if code else captured.out)
    assert ('daecore update' in captured.out) is (status == 'failed')
