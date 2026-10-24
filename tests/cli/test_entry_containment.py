"""Real interpreter handoffs never import an obsolete seed CLI or MCP launcher."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.relay_support.environment import HANDOFF_ENV_VARS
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


@pytest.mark.ci
@pytest.mark.parametrize('command', ['daecore', 'daecore-mcp'])
def test_refreshed_stub_falls_through_to_a_seed_without_the_environment_module(tmp_path, command):
    seed = tmp_path / 'seed'
    python = _poisoned_seed(seed)
    site = seed / (
        'Lib/site-packages' if os.name == 'nt'
        else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
    )
    support = site / 'daecore/relay_support'
    support.mkdir()
    (support / '__init__.py').write_text('', encoding='utf-8')
    assert not (support / 'environment.py').exists()
    values = {name: 'legacy-' + name for name in sorted(HANDOFF_ENV_VARS)}
    probe = (
        'import json, os, sys\n'
        'def main():\n'
        f'    print(json.dumps({{"entry": __name__, "handoffs": {{name: os.environ.get(name) for name in {list(values)!r}}}}}))\n'
        '    raise SystemExit(7)\n'
    )
    (site / 'daecore/cli.py').write_text(probe, encoding='utf-8')
    (site / 'daecore/scripts/mcp_launcher.py').write_text(probe, encoding='utf-8')
    home = tmp_path / 'fresh-home'
    env = dict(os.environ, DAECORE_HOME=str(home), **values)
    wrapper = f'import sys, _daecore_entry; sys.argv[0] = {command!r}; _daecore_entry.main()'
    result = subprocess.run(
        [str(python), '-I', '-c', wrapper], env=env, cwd=tmp_path,
        capture_output=True, text=True, timeout=15,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    assert result.returncode == 7, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    assert observed['entry'] == ('daecore.cli' if command == 'daecore' else 'daecore.scripts.mcp_launcher')
    assert observed['handoffs'] == values
    assert not (home / 'runtime').exists()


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
        assert 'reinstall' in result.stderr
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
