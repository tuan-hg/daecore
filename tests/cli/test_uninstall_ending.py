"""An uninstall ends on what happened: the launcher that deletes its last files also closes its screen.

Windows cannot delete a program while it runs, so the uninstall leaves its runtime to the launcher that
waits outside it. Only one of the two may print the verdict: the launcher when both can do this, and the
uninstall itself when either is older.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import _daecore_entry as entry
from daecore import home_pointer
from daecore.relay_support import environment
from tests._helpers.runtime_targets import make_runtime_target
from tests.cli.test_uninstall_bundle import (
    _make_home,
    _run_from_runtime,
    _stub_key_deletion,
    _stub_stopped_daemon,
    _uninstall_args,
)
from tests.term.shape import closing_verdicts

windows_only = pytest.mark.skipif(sys.platform != 'win32', reason='only the Windows launcher outlives the uninstall')
KEPT = 'Only your encrypted memory remains in this folder'
PURGED = 'Daecore home and memory removed'
_REMOVAL = ['C:/tools/uv.exe', 'tool', 'uninstall', 'daecore']


@pytest.fixture
def launched(tmp_path, monkeypatch):
    """Run the launcher over an uninstall that exits with ``status``, removing the runtime as ``remove`` does."""
    home = tmp_path / 'home'
    runtime = make_runtime_target(home, 'daecore-1.0.0')
    (runtime.parent / 'current').write_text(str(runtime))
    home_pointer.record_home(home)
    offered, handed = [], []

    def launch(status, *, remove=None, removal=None, args=('uninstall',)):
        monkeypatch.setattr(entry, 'command_removal', lambda _seed: removal)
        monkeypatch.setattr(entry, 'remove_command_after_exit', lambda *asked: handed.append(asked) or True)
        monkeypatch.setattr(entry, 'runtime_run', lambda _argv, **options: offered.append(options['env'])
                            or SimpleNamespace(returncode=status))
        if remove is not None:
            monkeypatch.setattr(entry, 'remove_uninstalled_runtime', lambda _home, _target, *, purge: remove(purge))
        monkeypatch.setattr(sys, 'argv', ['daecore', *args])
        with pytest.raises(SystemExit) as finished:
            entry.main()
        return finished.value.code

    return SimpleNamespace(launch=launch, home=home, runtime=runtime, offered=offered, handed=handed)


@windows_only
@pytest.mark.parametrize(('status', 'purge', 'detail'), [
    (environment.END_UNINSTALL_EXIT, False, KEPT), (environment.END_PURGE_EXIT, True, PURGED)], ids=['keep', 'purge'])
def test_the_verdict_comes_after_the_program_files_are_gone(launched, capsys, status, purge, detail):
    asked = []

    def remove(purges):
        asked.append(purges)
        assert 'Removed' not in capsys.readouterr().out, 'nothing may say removed while files are still there'
        return 0

    assert launched.launch(status, remove=remove) == 0

    assert asked == [purge]
    assert closing_verdicts(capsys.readouterr().out) == [f'Removed from this device — {detail}']


@windows_only
def test_files_that_stay_end_the_uninstall_as_not_finished(launched, capsys, monkeypatch):
    """The green check used to stand above the error that said files remain."""
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    with open(launched.runtime / 'pyvenv.cfg', 'rb'):
        assert launched.launch(environment.END_UNINSTALL_EXIT, removal=_REMOVAL) == 1

    shown = capsys.readouterr()
    assert closing_verdicts(shown.out) == [
        'Uninstall did not finish — Everything else was removed; your encrypted memory is still in this folder']
    assert 'Program files remain' in shown.err and str(launched.home / 'runtime') in shown.err
    assert 'run `daecore uninstall` again' in shown.err
    assert launched.handed == [] and 'Daecore command' not in shown.out, 'the retry needs the command'


@windows_only
@pytest.mark.parametrize('status', [environment.REMOVE_RUNTIME_EXIT, environment.REMOVE_HOME_EXIT])
def test_an_older_runtime_that_closed_its_own_screen_gets_no_second_verdict(launched, capsys, status):
    assert launched.launch(status, remove=lambda _purge: 0, removal=_REMOVAL) == 0

    assert capsys.readouterr().out == ''
    assert len(launched.handed) == 1


@windows_only
def test_the_command_row_comes_before_the_verdict(launched, capsys):
    assert launched.launch(environment.END_UNINSTALL_EXIT, remove=lambda _purge: 0, removal=_REMOVAL) == 0

    rows = [row.strip() for row in capsys.readouterr().out.splitlines() if row.strip()]
    assert rows[0] == ('· Daecore command — removed once this command exits; if it stays, run '
                       '`uv tool uninstall daecore`')
    assert rows[1].startswith('✓ Removed from this device')


@windows_only
@pytest.mark.parametrize(('verb', 'offers'), [('uninstall', True), ('status', False)])
def test_the_launcher_offers_its_ending_only_to_an_uninstall(launched, verb, offers):
    launched.launch(0, args=(verb,))
    assert (launched.offered[0].get(environment.LAUNCHER_ENDS_SCREEN) == '1') is offers


@windows_only
def test_a_row_shows_while_the_program_files_go(launched, monkeypatch):
    import shutil

    rows, during, remove = [], [], shutil.rmtree
    enter, leave = entry.Loader.__enter__, entry.Loader.__exit__
    monkeypatch.setattr(entry.Loader, '__enter__', lambda self: rows.append(self.label) or enter(self))
    monkeypatch.setattr(entry.Loader, '__exit__', lambda self, *error: rows.clear() or leave(self, *error))
    monkeypatch.setattr(shutil, 'rmtree', lambda path, **options: during.extend(rows) or remove(path, **options))

    assert launched.launch(environment.END_UNINSTALL_EXIT) == 0

    assert during == ['Deleting the program files'] and rows == []
    assert not (launched.home / 'runtime').exists()


@windows_only
def test_ctrl_c_while_the_program_files_go_says_what_may_stay(launched, capsys):
    def interrupted(_purge):
        raise KeyboardInterrupt

    assert launched.launch(environment.END_UNINSTALL_EXIT, remove=interrupted, removal=_REMOVAL) == 130

    shown = capsys.readouterr()
    assert 'Cancelled' in shown.err and str(launched.home) in shown.err
    assert 'Removed' not in shown.out and launched.handed == []


@pytest.mark.parametrize('purge', [False, True], ids=['keep', 'purge'])
def test_the_uninstall_leaves_its_ending_to_a_launcher_that_offers_it(tmp_path, monkeypatch, capsys, purge):
    from daecore.cli.commands import uninstall as uninstall_command

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})
    monkeypatch.setattr('daecore.security.key_material.credential_backend_available', lambda: True)
    monkeypatch.setenv('DAECORE_LAUNCHER_ENDS_SCREEN', '1')
    monkeypatch.setenv('DAECORE_LAUNCHER_REMOVES_COMMAND', '1')
    _run_from_runtime(monkeypatch, home)

    code = uninstall_command.cmd_uninstall(_uninstall_args(purge=purge, yes=True, tmp=tmp_path))

    assert code == (environment.END_PURGE_EXIT if purge else environment.END_UNINSTALL_EXIT)
    out = capsys.readouterr().out
    assert closing_verdicts(out) == [], 'the launcher closes this screen'
    assert 'Daecore command' not in out, 'the launcher says what became of it'
    assert ('Memory deleted — ' if purge else 'Memory kept — ') in out
    assert (home / 'runtime').is_dir()
