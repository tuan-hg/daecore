"""Runtime package installs share caching, targeting and failure behavior."""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import package_install
from daecore.inference import accelerator


@pytest.mark.parametrize('custody', [False, True])
def test_pip_ignores_workspace_and_environment_modules(tmp_path, monkeypatch, custody):
    from daecore.work import WorkArea

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    marker = tmp_path / 'imported'
    for name in ('pip', 'pathlib', 'sitecustomize'):
        (workspace / f'{name}.py').write_text(f'open({str(marker)!r}, "w").close()\nraise RuntimeError("shadow")\n')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PYTHONPATH', str(workspace))
    with WorkArea(tmp_path / 'home').allocate('source-wheels', reason='test finished') as work:
        work.payload.mkdir()
        result = subprocess.run(
            package_install.pip_command(sys.executable, ('--version',), work_path=work.path if custody else None),
            capture_output=True, text=True, timeout=20,
        )
    assert not marker.exists(), 'ambient code ran before or after the custody import'
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith('pip ')


@pytest.mark.parametrize('location', ['path', 'target', 'current', 'both', 'missing'])
def test_installer_resolution(tmp_path, monkeypatch, location):
    """A runtime's bundled uv outranks whatever uv is on PATH."""
    target = tmp_path / 'target' / 'python'
    current = tmp_path / 'current' / 'python'
    name = 'uv.exe' if sys.platform == 'win32' else 'uv'
    monkeypatch.setattr(package_install.sys, 'executable', str(current))
    on_path = location in {'path', 'both'}
    monkeypatch.setattr(package_install, 'find_executable', lambda _: '/tools/uv' if on_path else None)
    expected = '/tools/uv' if on_path else None
    if location in {'target', 'current', 'both'}:
        path = (target if location == 'target' else current).parent / name
        path.parent.mkdir()
        path.touch()
        expected = str(path)
    assert package_install.uv_executable(str(target)) == expected


@pytest.mark.parametrize('uv', [None, '/tools/uv'])
def test_accelerator_install_uses_target_cache_and_preserves_overlay_order(monkeypatch, uv):
    calls = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: uv)
    verdicts = iter([(False, 'missing'), (True, '')])
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda *a, **kw: next(verdicts))

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs['timeout'] == 900
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    accelerator.ensure_runtime_provider(accelerator.runtime_install_plan('cuda'), python_executable='/target/python')
    prefix = [uv, 'pip', 'install', '--python', '/target/python'] if uv else ['/target/python', '-I', '-X', 'utf8', '-m', 'pip', 'install']
    assert calls == [[*prefix, requirement] for requirement in accelerator.runtime_install_plan('cuda').install_requirements]


@pytest.mark.parametrize('failure', ['exit', 'timeout'])
def test_installer_failure_stops_instead_of_retrying_with_another_installer(monkeypatch, failure):
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        kwargs['stdout'].write(b'dependency conflict')
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    with pytest.raises(RuntimeError):
        package_install.install_packages('/target/python', ('daecore==0.2.0',), prefer_uv=True, timeout=900)
    assert len(calls) == 1


def test_published_updates_use_the_shared_installer(monkeypatch, tmp_path):
    from daecore.daemon.update import install_side_by_side

    calls = []
    monkeypatch.setattr(package_install, 'install_packages', lambda *args, **kwargs: calls.append((args, kwargs)))
    result = install_side_by_side(
        target_version="0.2.0", runtime_root=tmp_path,
        create_venv=lambda path: path.mkdir(), validate=lambda path: None,
    )
    assert result.status == "staged"
    (python, requirements), options = calls[0]
    assert Path(python).parent.parent == tmp_path / "daecore-0.2.0"
    assert requirements == ('daecore==0.2.0',)
    assert options == {'prefer_uv': True, 'compile': True}, 'published installs use the installer source installs use'


@pytest.mark.parametrize('explicit', [False, True])
def test_real_uv_ignores_workspace_configuration_and_keeps_explicit_policy(tmp_path, monkeypatch, explicit):
    uv = package_install.uv_executable(sys.executable)
    if uv is None:
        pytest.skip('prepared runtime has no uv')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'uv.toml').write_text('malformed = [')
    (workspace / 'pyproject.toml').write_text('[tool.uv.workspace]\nmembers = ["*"]\n')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.delenv('UV_NO_CONFIG', raising=False)
    monkeypatch.delenv('UV_CONFIG_FILE', raising=False)
    if explicit:
        monkeypatch.setenv('UV_CONFIG_FILE', 'uv.toml')
    real_run = subprocess.run

    def dry_run(command, **kwargs):
        assert command[0] == uv
        return real_run([*command, '--dry-run', '--offline'], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', dry_run)
    if explicit:
        with pytest.raises(RuntimeError, match='Failed to parse'):
            package_install.install_packages(sys.executable, ('pip',), prefer_uv=True)
    else:
        package_install.install_packages(sys.executable, ('pip',), prefer_uv=True)


@pytest.mark.parametrize('level', ['user', 'system', 'environment'])
def test_real_uv_keeps_operator_configuration_while_isolating_the_workspace(tmp_path, monkeypatch, level):
    uv = package_install.uv_executable(sys.executable)
    if uv is None:
        pytest.skip('prepared runtime has no uv')
    for key in ('UV_NO_CONFIG', 'UV_CONFIG_FILE', 'UV_INDEX', 'UV_DEFAULT_INDEX',
                'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'UV_FIND_LINKS', 'UV_PROJECT', 'UV_NO_INDEX'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'uv.toml').write_text('invalid = [', encoding='utf-8')
    (tmp_path / 'pyproject.toml').write_text('[tool.uv.workspace]\nmembers = ["*"]\n', encoding='utf-8')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    user, system = tmp_path / 'user', tmp_path / 'system'
    if os.name == 'nt':
        monkeypatch.setenv('APPDATA', str(user))
        # uv resolves system policy through SYSTEMDRIVE, not PROGRAMDATA.
        monkeypatch.setenv('SYSTEMDRIVE', str(system))
        system /= 'ProgramData'
    else:
        monkeypatch.setenv('XDG_CONFIG_HOME', str(user))
        monkeypatch.setenv('XDG_CONFIG_DIRS', str(system))
    name = 'daecore-policy-proof-' + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:8]
    stem = name.replace('-', '_') + '-0.0.0'
    wheels = tmp_path / 'wheels'
    wheels.mkdir()
    with zipfile.ZipFile(wheels / f'{stem}-py3-none-any.whl', 'w') as writer:
        writer.writestr(f'{stem}.dist-info/METADATA', f'Metadata-Version: 2.1\nName: {name}\nVersion: 0.0.0\n')
        writer.writestr(f'{stem}.dist-info/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        writer.writestr(f'{stem}.dist-info/RECORD', '')
    real_run = subprocess.run

    def dry_run(command, **kwargs):
        return real_run([*command, '--dry-run', '--offline'], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', dry_run)
    with pytest.raises(RuntimeError, match='No solution found'):
        package_install.install_packages(sys.executable, (name + '==0.0.0',), prefer_uv=True)
    if level == 'environment':
        monkeypatch.setenv('UV_NO_INDEX', '1')
        monkeypatch.setenv('UV_FIND_LINKS', 'wheels')
    else:
        policy = (user if level == 'user' else system) / 'uv/uv.toml'
        policy.parent.mkdir(parents=True)
        policy.write_text('[pip]\nno-index = true\nfind-links = [' + json.dumps(wheels.as_uri()) + ']\n', encoding='utf-8')
    package_install.install_packages(sys.executable, (name + '==0.0.0',), prefer_uv=True)


def test_pip_keeps_relative_explicit_configuration(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'pip.ini').write_text('invalid explicit policy', encoding='utf-8')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PIP_CONFIG_FILE', 'pip.ini')
    real_run = subprocess.run

    def inspect_configuration(command, **kwargs):
        assert command[:6] == [sys.executable, '-I', '-X', 'utf8', '-m', 'pip']
        # Exercise pip's actual configuration loader without installing anything.
        return real_run([*command[:6], 'config', 'debug'], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', inspect_configuration)
    with pytest.raises(RuntimeError, match='Configuration file could not be loaded'):
        package_install.install_packages(sys.executable, ('unused',))
