"""The Windows launcher has the installer remove the `daecore` command once a finished uninstall exits.

Windows refuses to delete a running program, and the launcher runs from the tool environment the
removal deletes. The real-installer tests install a small `daecore` tool that carries this
checkout's launcher, with uv or pipx, into folders of their own, and run the real removal.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import _daecore_entry as entry
from daecore import home_pointer
from daecore.relay_support import environment
from tests._helpers.runtime_targets import make_runtime_target

windows_only = pytest.mark.skipif(sys.platform != 'win32', reason='only the Windows launcher outlives the uninstall')
_EXE = '.exe' if os.name == 'nt' else ''

_UNINSTALL = ['C:/tools/uv.exe', 'tool', 'uninstall', 'daecore']


def _installed_runtime(tmp_path):
    home = tmp_path / 'home'
    runtime = make_runtime_target(home, 'daecore-1.0.0')
    (runtime.parent / 'current').write_text(str(runtime))
    home_pointer.record_home(home)


@windows_only
@pytest.mark.parametrize(('verb', 'removal', 'offered'), [
    ('uninstall', _UNINSTALL, True),
    ('uninstall', None, False),  # no installer to ask: the receipt names the command instead
    ('status', _UNINSTALL, False),
])
def test_the_launcher_offers_to_remove_the_command_only_for_an_uninstall_it_can_finish(
        tmp_path, monkeypatch, verb, removal, offered):
    _installed_runtime(tmp_path)
    environments = []
    monkeypatch.setattr(entry, 'command_removal', lambda _seed: removal)
    monkeypatch.setattr(entry, 'runtime_run',
                        lambda argv, **options: environments.append(options['env']) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(sys, 'argv', ['daecore', verb])

    with pytest.raises(SystemExit):
        entry.main()

    assert (environments[0].get(environment.LAUNCHER_REMOVES_COMMAND) == '1') is offered


@windows_only
@pytest.mark.parametrize(('runtime_left', 'handed'), [(0, True), (1, False)])
def test_the_command_goes_only_after_the_runtime_is_gone(tmp_path, monkeypatch, runtime_left, handed):
    """A runtime that would not go keeps the command, which the retry it names needs."""
    _installed_runtime(tmp_path)
    handed_over = []
    monkeypatch.setattr(entry, 'command_removal', lambda _seed: _UNINSTALL)
    monkeypatch.setattr(entry, 'runtime_run',
                        lambda argv, **options: SimpleNamespace(returncode=environment.REMOVE_RUNTIME_EXIT))
    monkeypatch.setattr(entry, 'remove_uninstalled_runtime', lambda home, target, *, purge: runtime_left)
    monkeypatch.setattr(entry, 'remove_command_after_exit',
                        lambda seed, command: handed_over.append(command) or True)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'uninstall'])

    with pytest.raises(SystemExit) as finished:
        entry.main()

    assert finished.value.code == runtime_left
    assert (handed_over == [_UNINSTALL]) is handed


@windows_only
def test_a_removal_that_cannot_start_names_the_command_to_run(capsys, monkeypatch):
    monkeypatch.setattr(entry, 'remove_command_after_exit', lambda seed, command: False)

    monkeypatch.setattr(entry, 'remove_uninstalled_runtime', lambda home, target, *, purge: 0)

    assert entry.finish_uninstall(environment.REMOVE_RUNTIME_EXIT, Path('home'), Path('runtime'), seed=None,
                                  removal=_UNINSTALL, started=0.0) == 0
    shown = capsys.readouterr().err
    assert 'Daecore command remains' in shown and 'fix: uv tool uninstall daecore' in shown


def _seed(root: Path) -> Path:
    """A uv tool environment on this interpreter's base Python."""
    root.mkdir()
    (root / 'pyvenv.cfg').write_text(f'home = {Path(sys._base_executable).parent}\n', encoding='utf-8')
    (root / 'uv-receipt.toml').write_text(
        '[tool]\nrequirements = [{ name = "daecore" }]\n'
        f'entrypoints = [{{ name = "daecore", install-path = {json.dumps(str(root / "bin" / "daecore"))} }}]\n',
        encoding='utf-8')
    return root


@windows_only
@pytest.mark.parametrize('found', ['outside', 'inside', 'missing', 'current-folder', 'relative-entry'])
def test_only_an_installer_in_an_absolute_path_folder_outside_the_tool_is_asked(tmp_path, monkeypatch, found):
    """A copy inside the environment would hold the files it deletes, and a file in the current
    folder or a relative PATH entry could stand in for the installer."""
    seed = _seed(tmp_path / 'seed')
    folder = {'outside': tmp_path / 'bin', 'inside': seed / 'Scripts', 'missing': tmp_path / 'empty',
              'current-folder': tmp_path / 'here', 'relative-entry': tmp_path / 'here'}[found]
    folder.mkdir(parents=True, exist_ok=True)
    if found != 'missing':
        (folder / 'uv.exe').write_bytes(b'')
    # A normal Windows session searches the current folder first; some tool shells turn that off.
    monkeypatch.delenv('NoDefaultCurrentDirectoryInExePath', raising=False)
    monkeypatch.chdir(tmp_path / 'here' if found in ('current-folder', 'relative-entry') else tmp_path)
    listed = {'current-folder': tmp_path / 'empty', 'relative-entry': Path('.')}.get(found, folder)
    monkeypatch.setenv('PATH', str(listed))

    expected = [str(folder / 'uv.exe'), 'tool', 'uninstall', 'daecore'] if found == 'outside' else None
    assert entry.command_removal(seed) == expected
    assert entry.command_removal(None) is None


# --- the real installers ---------------------------------------------------------------------

_TOY = '''import os, sys
from pathlib import Path

import _daecore_entry as entry


def main():
    if sys.argv[1:] == ['hold']:
        print('holding', flush=True)
        sys.stdin.read()
        return 0
    if sys.argv[1:] != ['uninstall']:
        print('toy', flush=True)
        return 0
    # The runtime is gone; what the launcher does next is the code under test.
    entry.COMMAND_REMOVAL_WAIT_SECONDS = float(os.environ.get('TOY_REMOVAL_WAIT', entry.COMMAND_REMOVAL_WAIT_SECONDS))
    seed = entry._managed_seed_venv(Path(sys.prefix).resolve())
    removal = entry.command_removal(seed)
    if removal is None:
        print('no removal', file=sys.stderr)
        return 3
    entry.remove_uninstalled_runtime = lambda home, target, *, purge: 0
    return entry.finish_uninstall(entry.REMOVE_RUNTIME_EXIT, Path('home'), Path('runtime'), seed=seed,
                                  removal=removal, started=0.0)
'''


def _toy_wheel(directory: Path) -> Path:
    """A `daecore` wheel whose commands run this checkout's launcher, with no dependencies."""
    info = 'daecore-0.0.1.dist-info'
    files = {
        '_daecore_entry.py': Path(entry.__file__).read_bytes(),
        'toy_entry.py': _TOY.encode(),
        f'{info}/METADATA': b'Metadata-Version: 2.1\nName: daecore\nVersion: 0.0.1\n',
        f'{info}/WHEEL': b'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
        f'{info}/entry_points.txt': b'[console_scripts]\ndaecore = toy_entry:main\ndaecore-mcp = toy_entry:main\n',
    }
    record = [f'{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()},'
              f'{len(data)}' for name, data in files.items()]
    files[f'{info}/RECORD'] = ('\n'.join([*record, f'{info}/RECORD,,']) + '\n').encode()
    wheel = directory / 'daecore-0.0.1-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return wheel


def _install(installer: str, tmp_path: Path) -> SimpleNamespace:
    bin_dir = tmp_path / 'bin'
    if installer == 'uv':
        from uv import find_uv_bin

        uv = find_uv_bin()
        extra = {'UV_TOOL_DIR': str(tmp_path / 'tools'), 'UV_TOOL_BIN_DIR': str(bin_dir),
                 'UV_CACHE_DIR': str(tmp_path / 'cache'), 'UV_NO_CONFIG': '1',
                 'PATH': os.pathsep.join([str(Path(uv).parent), os.environ['PATH']])}
        command, venv = [uv, 'tool', 'install', '--offline', '--python', sys.executable], tmp_path / 'tools' / 'daecore'
    else:
        pipx = shutil.which('pipx')
        extra = {'PIPX_HOME': str(tmp_path / 'pipx'), 'PIPX_BIN_DIR': str(bin_dir), 'PIPX_MAN_DIR': str(tmp_path / 'man')}
        # A pipx in the user's site-packages cannot import under the test's redirected profile.
        if pipx is None or subprocess.run([pipx, '--version'], env={**os.environ, **extra},
                                          capture_output=True).returncode != 0:
            pytest.skip('no pipx runs under the isolated user profile')
        command, venv = [pipx, 'install', '--python', sys.executable], tmp_path / 'pipx' / 'venvs' / 'daecore'
    env = {**os.environ, **extra}
    done = subprocess.run([*command, str(_toy_wheel(tmp_path))], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (bin_dir / f'daecore{_EXE}').is_file()
    return SimpleNamespace(env=env, extra=extra, venv=venv, launcher=bin_dir / f'daecore{_EXE}',
                           mcp=bin_dir / f'daecore-mcp{_EXE}')


def _waiters(tool: SimpleNamespace) -> list[psutil.Process]:
    """The removal waiter for this tool: its plan names the tool's own programs."""
    marker = json.dumps(str(tool.launcher))[1:-1]
    found = []
    for process in psutil.process_iter(['cmdline']):
        cmdline = process.info['cmdline'] or []
        if len(cmdline) == 6 and cmdline[2] == '-c' and marker in cmdline[5]:
            found.append(process)
    return found


def _remains(tool: SimpleNamespace) -> list[str]:
    return [str(path) for path in (tool.venv, tool.launcher, tool.mcp) if path.exists()]


@windows_only
@pytest.mark.parametrize('installer', ['uv', 'pipx'])
def test_the_installer_removes_the_command_once_the_launcher_has_exited(tmp_path, installer):
    tool = _install(installer, tmp_path)

    done = subprocess.run([str(tool.launcher), 'uninstall'], env=tool.env, capture_output=True, text=True)

    assert (done.returncode, done.stderr) == (0, ''), done.stdout + done.stderr
    psutil.wait_procs(_waiters(tool), timeout=120)
    assert _remains(tool) == []


@windows_only
def test_a_daecore_command_still_running_keeps_the_whole_tool(tmp_path):
    """A removal that started anyway would stop part-way and leave a broken command."""
    tool = _install('uv', tmp_path)
    holder = subprocess.Popen([str(tool.mcp), 'hold'], env=tool.env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == 'holding'
        done = subprocess.run([str(tool.launcher), 'uninstall'], env={**tool.env, 'TOY_REMOVAL_WAIT': '10'},
                              capture_output=True, text=True)
        assert (done.returncode, done.stderr) == (0, ''), done.stdout + done.stderr
        waiters = _waiters(tool)
        assert len(waiters) == 1, 'the removal waiter is not waiting for the busy program'
        gone, _alive = psutil.wait_procs(waiters, timeout=120)
        assert [process.returncode for process in gone] == [1]
        assert len(_remains(tool)) == 3
    finally:
        holder.stdin.close()
        holder.wait(timeout=120)
    again = subprocess.run([str(tool.launcher)], env=tool.env, capture_output=True, text=True)
    assert again.stdout.strip() == 'toy'


# --- systems that delete a running program's files ------------------------------------------


@pytest.mark.parametrize('installer', ['uv', 'pipx'])
def test_an_uninstall_can_have_the_installer_remove_the_command_at_once(tmp_path, monkeypatch, installer):
    """Off Windows the uninstall asks the installer itself and reports what happened."""
    from daecore.daemon import runtime

    tool = _install(installer, tmp_path)
    for name, value in tool.extra.items():
        monkeypatch.setenv(name, value)

    assert runtime.remove_launcher_package(tool.venv) is None
    assert _remains(tool) == []


def test_a_command_whose_installer_is_not_on_path_stays_with_the_reason(tmp_path, monkeypatch):
    from daecore.daemon import runtime

    seed = _seed(tmp_path / 'seed')
    (tmp_path / 'empty').mkdir()
    monkeypatch.setenv('PATH', str(tmp_path / 'empty'))

    assert runtime.remove_launcher_package(seed) == 'its installer was not found on PATH'
