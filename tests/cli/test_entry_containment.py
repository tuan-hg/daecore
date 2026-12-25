"""Real interpreter handoffs never import an obsolete seed CLI or MCP launcher."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.relay_support.environment import (
    END_PURGE_EXIT,
    END_UNINSTALL_EXIT,
    REMOVE_HOME_EXIT,
    REMOVE_RUNTIME_EXIT,
)
from tests._helpers.runtime_targets import make_runtime_target

SRC = Path(__file__).resolve().parents[2] / 'src'


def _interpreter(root: Path, names: tuple[str, ...]) -> Path:
    configuration = Path(sys.prefix) / 'pyvenv.cfg'
    if not configuration.is_file():
        pytest.skip('the test requires a venv interpreter')
    binaries = root / ('Scripts' if os.name == 'nt' else 'bin')
    binaries.mkdir(parents=True, exist_ok=True)
    shutil.copy2(configuration, root / 'pyvenv.cfg')
    for name in names:
        shutil.copy2(sys.executable, binaries / (name + '.exe' if os.name == 'nt' else name))
    return binaries / ('python.exe' if os.name == 'nt' else 'python')


def _poisoned_seed(root: Path) -> Path:
    python = _interpreter(root, ('python',))
    site = root / ('Lib/site-packages' if os.name == 'nt' else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages')
    package = site / 'daecore'
    (package / 'scripts').mkdir(parents=True)
    shutil.copy2(SRC / '_daecore_entry.py', site / '_daecore_entry.py')
    for name in ('__init__.py', '__main__.py', '_error_mode.py', '_version.py', 'runtime_use.py'):
        shutil.copy2(SRC / 'daecore' / name, package / name)
    poison = "raise AssertionError('POISONED_SEED_PACKAGE_IMPORTED')\n"
    (package / 'cli.py').write_text(poison, encoding='utf-8')
    (package / 'scripts/__init__.py').write_text('', encoding='utf-8')
    (package / 'scripts/mcp_launcher.py').write_text(poison, encoding='utf-8')
    dist = site / 'daecore-0.2.0.dist-info'
    dist.mkdir()
    (root / 'pipx_metadata.json').write_text(
        json.dumps({'main_package': {'apps': ['daecore', 'daecore-mcp']}}), encoding='utf-8',
    )
    os.utime(dist, (1, 1))
    return python


def _installed_probe(target: Path) -> None:
    _interpreter(target, ('python', 'pythonw'))
    site = target / (
        'Lib/site-packages' if os.name == 'nt'
        else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
    )
    probe = (
        "import json, sys\n"
        "def main():\n"
        "    print(json.dumps({'prefix': sys.prefix, 'entry': __name__, 'argv': sys.argv}))\n"
        "    sys.exit(7)\n"
    )
    (site / 'daecore/cli.py').write_text(probe, encoding='utf-8')
    scripts = site / 'daecore/scripts'
    scripts.mkdir()
    (scripts / '__init__.py').write_text('', encoding='utf-8')
    (scripts / 'mcp_launcher.py').write_text(probe, encoding='utf-8')
    # Older stubs trust raw current. Reject any second visit to that authority,
    # including python -m daecore, so an intact fallback cannot bounce back to
    # a partial current that still has a wrapper. The wrappers themselves are
    # structural fixtures; the selected interpreter must enter the package.
    (site / '_daecore_entry.py').write_text(
        "raise AssertionError('LEGACY_STUB_RESELECTED_CURRENT')\n", encoding='utf-8',
    )
    shutil.copy2(SRC / 'daecore/__main__.py', site / 'daecore/__main__.py')


@pytest.mark.parametrize('spelling', ['daecore', 'daecore-mcp', 'module'])
@pytest.mark.parametrize('case', ['current', 'receipt', 'scan', 'legacy-partial', 'refuse'])
@pytest.mark.parametrize('reexec', [False, True])
def test_poisoned_seed_is_contained(tmp_path, spelling, case, reexec):
    seed_python = _poisoned_seed(tmp_path / 'seed')
    home = tmp_path / 'home'
    root = home / 'runtime'
    root.mkdir(parents=True)
    target = root / 'daecore-selected'
    if case != 'refuse':
        target = make_runtime_target(home, 'daecore-selected')
        _installed_probe(target)
    else:
        target.mkdir()
    os.utime(target, (20, 20))
    current = target if case == 'current' else root / 'daecore-missing'
    if case == 'legacy-partial':
        current = make_runtime_target(home, 'daecore-partial')
        wrapper = current / ('Scripts/daecore-mcp.exe' if os.name == 'nt' else 'bin/daecore-mcp')
        wrapper.unlink()
    (root / 'current').write_text(str(current), encoding='utf-8')
    if case in {'receipt', 'scan'}:
        (home / 'update-state.json').write_text(json.dumps({
            'runtime_target': str(target if case == 'receipt' else root / 'daecore-other-missing'),
        }), encoding='utf-8')
    if spelling == 'module':
        command = [str(seed_python), '-m', 'daecore', 'status', 'extra-arg']
    else:
        # Execute the generated console wrappers' exact entry call while
        # preserving the command name that selects the CLI or MCP route.
        wrapper = f"import sys, _daecore_entry; sys.argv[0] = {spelling!r}; _daecore_entry.main()"
        command = [str(seed_python), '-c', wrapper, 'status', 'extra-arg']
    env = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'DAECORE_SEED_VENV', 'DAECORE_REEXEC', '__PYVENV_LAUNCHER__'):
        env.pop(name, None)
    env['DAECORE_HOME'] = str(home)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if reexec:
        env['DAECORE_REEXEC'] = '1'
    result = subprocess.run(
        command, env=env, cwd=tmp_path, capture_output=True, text=True,
        encoding='utf-8', errors='replace', timeout=15,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    assert 'POISONED_SEED_PACKAGE_IMPORTED' not in result.stdout + result.stderr
    if case == 'refuse':
        assert result.returncode == 1, result.stderr
        assert not result.stdout
        assert 'runtime/current' in result.stderr
        assert 'update-state.json' in result.stderr
        assert 'runtime/daecore-' in result.stderr
        assert '`daecore update`' in result.stderr
    else:
        assert result.returncode == 7, result.stderr
        observed = json.loads(result.stdout)
        assert Path(observed['prefix']) == target
        expected_entry = 'daecore.scripts.mcp_launcher' if spelling == 'daecore-mcp' else 'daecore.cli'
        assert observed['entry'] == expected_entry
        assert observed['argv'] == [
            'daecore-mcp' if spelling == 'daecore-mcp' else 'daecore', 'status', 'extra-arg',
        ]


@pytest.mark.parametrize('spelling', ['daecore', 'daecore-mcp'])
@pytest.mark.parametrize('foreign', ['seed/site-packages', 'checkout/src'])
@pytest.mark.parametrize('fallback', [False, True])
def test_selected_prefix_cannot_import_a_foreign_package(tmp_path, spelling, foreign, fallback):
    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    _installed_probe(target)
    (home / 'runtime/current').write_text(str(target if not fallback else home / 'runtime/missing'))
    source = tmp_path / foreign
    scripts = source / 'daecore/scripts'
    scripts.mkdir(parents=True)
    (source / 'daecore/__init__.py').write_text('')
    (scripts / '__init__.py').write_text('')
    poison = "raise AssertionError('FOREIGN_PACKAGE_IMPORTED')\n"
    (source / 'daecore/cli.py').write_text(poison)
    (scripts / 'mcp_launcher.py').write_text(poison)
    shutil.copy2(SRC / '_daecore_entry.py', source / '_daecore_entry.py')
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    wrapper = f"import sys, _daecore_entry; sys.argv[0] = {spelling!r}; _daecore_entry.main()"
    env = dict(os.environ, DAECORE_HOME=str(home), PYTHONPATH=str(source))
    result = subprocess.run(
        [str(python), '-c', wrapper, 'status'], env=env, cwd=tmp_path,
        capture_output=True, text=True, timeout=15,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    assert result.returncode == 7, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    assert Path(observed['prefix']) == target
    assert observed['entry'] == ('daecore.cli' if spelling == 'daecore' else 'daecore.scripts.mcp_launcher')
    assert observed['argv'] == [spelling, 'status']


def _uninstall_probe(target: Path, status: int) -> None:
    """The selected runtime's CLI, running from its own interpreter until it exits."""
    _installed_probe(target)
    site = target / (
        'Lib/site-packages' if os.name == 'nt'
        else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
    )
    (site / 'daecore/cli.py').write_text(
        "import json, os, sys\n"
        "def main():\n"
        "    print(json.dumps({'prefix': sys.prefix, 'waiting': os.environ.get('DAECORE_LAUNCHER_WAITING')}))\n"
        f"    sys.exit({status})\n",
        encoding='utf-8',
    )


def _run_launcher(python: Path, home: Path, cwd: Path, *, source: Path | None = None) -> subprocess.CompletedProcess:
    wrapper = "import sys, _daecore_entry; sys.argv[0] = 'daecore'; _daecore_entry.main()"
    # A finished uninstall has the installer it finds remove `daecore`. No test may reach the one on this machine,
    # whose own settings (PIPX_HOME) can name a real installation, so PATH holds none.
    env = dict(os.environ, DAECORE_HOME=str(home), DAECORE_LAUNCHER_WAITING='ambient',
               PATH=str(Path(os.environ['SYSTEMROOT']) / 'System32'))
    for name in ('PYTHONPATH', 'PYTHONHOME', 'DAECORE_SEED_VENV', '__PYVENV_LAUNCHER__'):
        env.pop(name, None)
    if source is not None:
        env['PYTHONPATH'] = str(source)
    return subprocess.run(
        [str(python), '-c', wrapper, 'uninstall', '--yes'], env=env, cwd=cwd,
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


@pytest.mark.skipif(os.name != 'nt', reason='POSIX replaces the launcher, and can unlink running files')
@pytest.mark.parametrize('ends', [False, True], ids=['runtime-ends', 'launcher-ends'])
@pytest.mark.parametrize('bundle', [False, True], ids=['purged', 'bundle-retained'])
def test_launcher_removes_the_runtime_a_finished_uninstall_ran_from(tmp_path, bundle, ends):
    seed_python = _poisoned_seed(tmp_path / 'seed')
    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    keeps, purges = (END_UNINSTALL_EXIT, END_PURGE_EXIT) if ends else (REMOVE_RUNTIME_EXIT, REMOVE_HOME_EXIT)
    _uninstall_probe(target, keeps if bundle else purges)
    (home / 'runtime/current').write_text(str(target), encoding='utf-8')
    # As the uninstall leaves the home: nothing but the runtime and any bundle.
    (home / 'work/.publication.lock').unlink()
    (home / 'work').rmdir()
    if bundle:
        (home / 'orphaned.json').write_text('{}', encoding='utf-8')

    result = _run_launcher(seed_python, home, tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    probe, *ending = result.stdout.splitlines()
    observed = json.loads(probe)
    assert Path(observed['prefix']) == target and observed['waiting'] == '1'
    # A pipe gets the verdict in UTF-8, as the runtime's part of the same output is.
    assert [row.split(' · ')[0] for row in ending if row] == (
        ['✓ Removed from this device', '  Only your encrypted memory remains in this folder' if bundle
         else '  Daecore home and memory removed'] if ends else [])
    assert not (home / 'runtime').exists()
    assert home.exists() is bundle


@pytest.mark.skipif(os.name != 'nt', reason='only the Windows launcher waits for its child')
@pytest.mark.parametrize('status', [0, 1, 7])
def test_launcher_removes_nothing_on_any_other_exit(tmp_path, status):
    seed_python = _poisoned_seed(tmp_path / 'seed')
    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    _uninstall_probe(target, status)
    (home / 'runtime/current').write_text(str(target), encoding='utf-8')

    result = _run_launcher(seed_python, home, tmp_path)

    assert result.returncode == status, result.stdout + result.stderr
    assert (target / 'pyvenv.cfg').is_file() and (home / 'runtime/current').is_file()


@pytest.mark.skipif(os.name != 'nt', reason='only the Windows launcher waits for its child')
def test_launcher_inside_the_runtime_cannot_offer_to_remove_it(tmp_path):
    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    _uninstall_probe(target, REMOVE_RUNTIME_EXIT)
    (home / 'runtime/current').write_text(str(target), encoding='utf-8')
    source = tmp_path / 'stub'
    source.mkdir()
    shutil.copy2(SRC / '_daecore_entry.py', source / '_daecore_entry.py')

    result = _run_launcher(target / 'Scripts/python.exe', home, tmp_path, source=source)

    assert result.returncode == REMOVE_RUNTIME_EXIT, result.stdout + result.stderr
    assert json.loads(result.stdout)['waiting'] is None
    assert (target / 'pyvenv.cfg').is_file()


def _selected_runtime(home: Path) -> Path:
    target = make_runtime_target(home, 'daecore-selected')
    (home / 'runtime/current').write_text(str(target), encoding='utf-8')
    return target


@pytest.mark.skipif(os.name != 'nt', reason='an open file blocks a folder move only on Windows')
def test_a_busy_runtime_file_leaves_the_runtime_whole_and_working(tmp_path, monkeypatch, capsys):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = _selected_runtime(home)
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    with open(target / 'pyvenv.cfg', 'rb'):
        assert entry.remove_uninstalled_runtime(home, target, purge=False) == 1

    error = capsys.readouterr().err
    assert str(home / 'runtime') in error and 'run `daecore uninstall` again' in error
    assert entry.select_runtime(home).target == target.resolve()
    assert entry.remove_uninstalled_runtime(home, target, purge=False) == 0
    assert not (home / 'runtime').exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_process_running_from_the_runtime_keeps_it(tmp_path, monkeypatch):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = _selected_runtime(home)
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    # The pin every process holds while it runs from a runtime, as a concurrent setup would.
    with entry.RuntimeUsePin(target) as pin:
        assert entry.remove_uninstalled_runtime(home, target, purge=False) == 1
        assert entry.select_runtime(home).target == target.resolve()

    assert entry.remove_uninstalled_runtime(home, target, purge=False) == 0
    assert not (home / 'runtime').exists()
    assert not pin.gate.exists()  # Nothing of it stays in the control folder either.


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_file_going_during_the_walk_does_not_count_as_finished(tmp_path, monkeypatch):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    remove = shutil.rmtree
    walks = []

    def goes_once(path, **options):
        walks.append(path)
        if len(walks) == 1:
            raise FileNotFoundError('a file went during the walk')
        remove(path, **options)

    monkeypatch.setattr(shutil, 'rmtree', goes_once)

    assert entry.remove_uninstalled_runtime(home, target, purge=False) == 0

    assert len(walks) == 2
    assert not (home / 'runtime').exists()
    assert [entry.name for entry in home.iterdir() if entry.name.startswith('.runtime-removing')] == []


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_runtime_rebuilt_after_the_move_is_never_touched(tmp_path, monkeypatch):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    remove = shutil.rmtree
    walks = []

    def rebuilt_while_blocked(path, **options):
        walks.append(path)
        if len(walks) == 1:
            (home / 'runtime' / 'daecore-rebuilt').mkdir(parents=True)
            raise PermissionError('a scanner holds a file')
        remove(path, **options)

    monkeypatch.setattr(shutil, 'rmtree', rebuilt_while_blocked)

    assert entry.remove_uninstalled_runtime(home, target, purge=False) == 0

    assert len(walks) == 2
    assert (home / 'runtime' / 'daecore-rebuilt').is_dir()
    assert not target.exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_folder_that_will_not_delete_after_the_move_is_named(tmp_path, monkeypatch, capsys):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    def blocked(_path, **_options):
        raise PermissionError('a scanner holds a file')

    monkeypatch.setattr(shutil, 'rmtree', blocked)

    assert entry.remove_uninstalled_runtime(home, target, purge=False) == 1

    error = capsys.readouterr().err
    assert '.runtime-removing' in error and 'delete it once nothing is using it' in error
    assert not (home / 'runtime').exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_purge_removes_the_home_and_the_managed_python_its_runtime_ran_on(tmp_path, monkeypatch):
    import _daecore_entry as entry

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    python = entry.managed_python_root() / 'cpython-3.14.10' / 'python.exe'
    python.parent.mkdir(parents=True)
    python.touch()
    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    (target / 'pyvenv.cfg').write_text(f'home = {python.parent}\ninclude-system-site-packages = false\n')
    # By now the uninstall has removed the rest of the home; the launcher removes what it ran from.
    for left in home.iterdir():
        if left.name != 'runtime':
            shutil.rmtree(left)
    pointer = entry.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(entry.encode_home_pointer(home))

    assert entry.remove_uninstalled_runtime(home, target, purge=True) == 0

    assert not home.exists() and not entry.managed_python_root().exists()
    assert not pointer.exists(), 'a later setup starts at the default folder'


def test_forgetting_a_purged_home_keeps_a_record_that_names_another(tmp_path, monkeypatch):
    import _daecore_entry as entry

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'local'))
    pointer = entry.home_pointer_path()
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(entry.encode_home_pointer(tmp_path / 'installed'))

    entry.forget_home_location(tmp_path / 'scratch')
    assert entry.read_home_pointer() == tmp_path / 'installed'

    entry.forget_home_location(tmp_path / 'installed')
    assert not pointer.exists()
    entry.forget_home_location(tmp_path / 'installed')


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_purge_reports_a_home_that_will_not_go(tmp_path, monkeypatch, capsys):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    target = make_runtime_target(home, 'daecore-selected')
    (home / 'left-behind.txt').write_text('a program wrote this after the purge', encoding='utf-8')
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    assert entry.remove_uninstalled_runtime(home, target, purge=True) == 1

    assert str(home) in capsys.readouterr().err
    assert (home / 'left-behind.txt').is_file() and not (home / 'runtime').exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_an_already_extended_home_spelling_is_removed(tmp_path):
    import _daecore_entry as entry

    home = tmp_path / 'home'
    make_runtime_target(home, 'daecore-selected')
    extended = Path(chr(92) * 2 + '?' + chr(92) + str(home))

    assert entry.remove_uninstalled_runtime(extended, extended / 'runtime' / 'daecore-selected', purge=False) == 0

    assert not (home / 'runtime').exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_a_runtime_folder_replaced_by_a_link_is_never_followed(tmp_path, monkeypatch):
    import _winapi

    import _daecore_entry as entry

    home = tmp_path / 'home'
    home.mkdir()
    elsewhere = tmp_path / 'elsewhere' / 'daecore-selected'
    elsewhere.mkdir(parents=True)
    (elsewhere / 'keep.txt').write_text('outside the home', encoding='utf-8')
    _winapi.CreateJunction(str(elsewhere.parent), str(home / 'runtime'))
    monkeypatch.setattr(entry, 'RUNTIME_REMOVAL_WAIT_SECONDS', 0.2)

    assert entry.remove_uninstalled_runtime(home, home / 'runtime' / 'daecore-selected', purge=False) == 1

    assert (elsewhere / 'keep.txt').read_text(encoding='utf-8') == 'outside the home'


@pytest.mark.skipif(os.name != 'nt', reason='the Windows launcher owns this removal')
def test_removal_reaches_read_only_files_beyond_the_path_limit(tmp_path, monkeypatch):
    import _daecore_entry as entry
    from daecore.filesystem_walk import physical_path

    home = tmp_path / 'home'
    prefix = home / 'runtime' / 'daecore-retired'
    deep = prefix / ('y' * (257 - len(str(prefix)) - 1))
    leaf = physical_path(deep / 'module.cpython-314.pyc')
    leaf.parent.mkdir(parents=True)
    leaf.write_bytes(b'cached bytecode')
    os.chmod(leaf, stat.S_IREAD)
    assert len(str(deep)) == 257
    remove = shutil.rmtree
    walked = []
    monkeypatch.setattr(shutil, 'rmtree', lambda path, **options: (walked.append(path), remove(path, **options)))

    assert entry.remove_uninstalled_runtime(home, prefix, purge=True) == 0

    assert not home.exists()
    # A machine with long paths switched on removes this tree either way, so name the route that needs no switch.
    assert walked[0].startswith(chr(92) * 2 + '?' + chr(92))
