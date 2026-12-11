"""The version notice: one line when a newer Daecore exists, and setup's offer to update first."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.cli import dispatch, version_notice
from daecore.cli.commands import setup as setup_commands
from daecore.daemon import release_notices, runtime
from daecore.daemon.update import state as update_state
from daecore.relay_support import runtime_selection


class _Tty:
    def isatty(self) -> bool:
        return True


def _at_a_terminal(monkeypatch) -> None:
    """Make the command's output a terminal; a fixture cannot, since capture resets the streams."""
    monkeypatch.setattr(dispatch.sys, 'stdout', _Tty())


def _drift(seed: str = '0.3.1', active: str = '0.3.0'):
    return lambda: SimpleNamespace(seed_version=seed, active_version=active)


def _status() -> argparse.Namespace:
    return argparse.Namespace(cmd='status', json=False, format=None)


def test_a_newer_daecore_command_shows_on_every_command_and_writes_nothing(monkeypatch, capsys):
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr(runtime, 'detect_seed_drift', _drift())
    monkeypatch.setattr(release_notices, 'claim_human_release_notice',
                        lambda: pytest.fail('a newer Daecore command needs no daily claim'))
    for _ in range(2):
        dispatch._maybe_release_notice(_status())
        assert capsys.readouterr().err == (
            'Newest version available: v0.3.1, current version v0.3.0 → run daecore update\n')


def test_a_source_install_names_the_newer_commit_and_its_folder(monkeypatch, capsys):
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr(runtime, 'detect_seed_drift', lambda: None)
    notice = release_notices.ReleaseNotice('1a2b3c4d5e6f7a8b9c0d', True, '0.3.0+srcabc',
                                           r'daecore update --source C:\projects\daecore')
    monkeypatch.setattr(release_notices, 'claim_human_release_notice', lambda: notice)
    dispatch._maybe_release_notice(_status())
    assert capsys.readouterr().err == (
        'Newest version available: commit 1a2b3c4d5e6f, current version v0.3.0 → '
        'run daecore update --source C:\\projects\\daecore\n')


def test_a_command_shows_its_notice_once(monkeypatch, capsys):
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr(runtime, 'detect_seed_drift', _drift())
    args = _status()
    dispatch._maybe_release_notice(args)
    dispatch._maybe_release_notice(args)
    assert capsys.readouterr().err.count('Newest version available') == 1


def test_the_daily_claim_names_the_release_and_the_command(tmp_path, monkeypatch):
    path = tmp_path / 'update-state.json'
    monkeypatch.setattr(update_state, 'update_state_path', lambda: path)
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    (tmp_path / 'daecore.toml').write_bytes(b'schema_version = 2\n[updates]\ncheck = true\n')
    update_state.write_update_state(update_state.UpdateState(
        source_kind='published', installed_version='0.3.0', runtime_target=str(tmp_path / 'runtime'),
        latest_version='0.3.1'), path)
    assert release_notices.claim_human_release_notice(now=100.0) == release_notices.ReleaseNotice(
        '0.3.1', False, '0.3.0', 'daecore update')
    assert json.loads(path.read_text(encoding='utf-8'))['human_notified_at'] == 100.0


class Launcher:
    """The Daecore command a newer pipx or uv install left: what it was asked to run, how each
    run ended, and the runtime selected before and after the update."""

    def __init__(self, monkeypatch, tmp_path, codes=(0, 0), runtimes=('daecore-0.3.0', 'daecore-0.3.1')):
        self.ran: list[list[str]] = []
        self.killed = False
        self.codes = iter(codes)
        seed = tmp_path / 'seed'
        command = seed / ('Scripts/daecore.exe' if sys.platform == 'win32' else 'bin/daecore')
        command.parent.mkdir(parents=True)
        command.write_bytes(b'')
        self.command = str(command)
        selected = iter(tmp_path / name for name in runtimes)
        monkeypatch.setattr(runtime, 'recorded_seed_venv', lambda: seed)
        monkeypatch.setattr(runtime_selection, 'select_runtime', lambda _home: SimpleNamespace(target=next(selected)))
        monkeypatch.setattr(subprocess, 'Popen', self._start)

    def _start(self, command, **_options):
        self.ran.append(command)
        return _Child(self)


class _Child:
    """One started command: each wait takes the next ending, and an interrupt is raised."""

    def __init__(self, launcher: Launcher):
        self.launcher = launcher

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        return False

    def wait(self) -> int:
        ending = next(self.launcher.codes)
        if isinstance(ending, BaseException):
            raise ending
        return ending

    def kill(self) -> None:
        self.launcher.killed = True


def _setup(yes: bool = False) -> argparse.Namespace:
    return argparse.Namespace(cmd='setup', yes=yes)


@pytest.fixture
def ahead(monkeypatch):
    monkeypatch.setattr(runtime, 'detect_seed_drift', _drift())
    monkeypatch.setattr(sys, 'stdin', _Tty())


def test_setup_continues_after_update_installs_behind_a_completed_uninstall(ahead, monkeypatch, tmp_path):
    from tests.setup.test_install_liveness import finished_uninstall

    finished_uninstall()
    launcher = Launcher(monkeypatch, tmp_path, codes=(4, 0))
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: True)
    assert version_notice.offer_update(_setup(), ['setup']) == 0
    assert launcher.ran == [[launcher.command, 'update'], [launcher.command, 'setup']]


def test_setup_asks_and_on_yes_updates_then_sets_up_again(ahead, monkeypatch, tmp_path, capsys):
    launcher = Launcher(monkeypatch, tmp_path, codes=(0, 7))
    asked = []
    monkeypatch.setattr(term, 'confirm', lambda prompt, **_kwargs: asked.append(prompt) or True)
    assert version_notice.offer_update(_setup(), ['setup', '--host', 'detected']) == 7
    assert asked == ['Update to v0.3.1 before setting up?']
    assert launcher.ran == [[launcher.command, 'update'], [launcher.command, 'setup', '--host', 'detected']]
    assert 'Newest version available: v0.3.1' in capsys.readouterr().err


def test_a_failed_update_ends_setup_with_its_code(ahead, monkeypatch, tmp_path):
    launcher = Launcher(monkeypatch, tmp_path, codes=(1,))
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: True)
    assert version_notice.offer_update(_setup(), ['setup']) == 1
    assert launcher.ran == [[launcher.command, 'update']]


def test_ctrl_c_waits_while_the_update_cancels(ahead, monkeypatch, tmp_path):
    """Ctrl-C reaches the update too; killing it would leave its own children running."""
    launcher = Launcher(monkeypatch, tmp_path, codes=(KeyboardInterrupt(), 130))
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: True)
    try:
        code = version_notice.offer_update(_setup(), ['setup'])
    except KeyboardInterrupt:
        pytest.fail('Ctrl-C ended setup while the update was still cancelling')
    assert code == 130
    assert launcher.ran == [[launcher.command, 'update']]
    assert not launcher.killed


def test_an_update_with_nothing_newer_carries_on_with_this_setup(ahead, monkeypatch, tmp_path):
    """The update takes the newest stable release, which a pre-release command can be ahead
    of; starting setup again would only ask the same question again."""
    launcher = Launcher(monkeypatch, tmp_path, runtimes=('daecore-0.3.0', 'daecore-0.3.0'))
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: True)
    assert version_notice.offer_update(_setup(), ['setup']) is None
    assert launcher.ran == [[launcher.command, 'update']]


def test_declining_carries_on_with_this_version(ahead, monkeypatch, tmp_path):
    launcher = Launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: False)
    assert version_notice.offer_update(_setup(), ['setup']) is None
    assert launcher.ran == []


@pytest.mark.parametrize('unattended', ['yes', 'no terminal'])
def test_yes_and_unattended_setup_only_show_the_notice(ahead, monkeypatch, tmp_path, capsys, unattended):
    launcher = Launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: pytest.fail('--yes never chooses'))
    if unattended == 'no terminal':
        monkeypatch.setattr(sys, 'stdin', None)
    assert version_notice.offer_update(_setup(yes=unattended == 'yes'), ['setup', '--yes']) is None
    assert launcher.ran == []
    assert 'Newest version available: v0.3.1' in capsys.readouterr().err


def test_setup_shows_the_line_when_its_output_goes_to_a_file(ahead, monkeypatch, tmp_path, capsys):
    """An unattended setup is not an ordinary command's pipe: the line shows, nothing is asked."""
    launcher = Launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(term, 'confirm', lambda *_args, **_kwargs: pytest.fail('--yes never chooses'))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'setup', '--yes'])

    @contextmanager
    def admitted(_operation_type, **_options):
        yield SimpleNamespace(cli_exit_code=None)

    monkeypatch.setattr('daecore.operations.runtime.operation_scope', admitted)
    monkeypatch.setattr(setup_commands, 'cmd_setup', lambda _args: 0)
    assert dispatch._dispatch() == 0
    assert launcher.ran == []
    assert 'Newest version available: v0.3.1' in capsys.readouterr().err


def test_setup_with_nothing_newer_says_nothing(monkeypatch, capsys):
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr(runtime, 'detect_seed_drift', lambda: None)
    assert version_notice.offer_update(_setup(), ['setup']) is None
    assert capsys.readouterr().err == ''


def test_a_notice_never_blocks_a_command(monkeypatch, capsys):
    _at_a_terminal(monkeypatch)
    def broken():
        raise OSError('unreadable')

    monkeypatch.setattr(runtime, 'detect_seed_drift', broken)
    dispatch._maybe_release_notice(_status())
    assert version_notice.offer_update(_setup(), ['setup']) is None
    assert capsys.readouterr().err == ''
