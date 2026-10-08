"""Runtime package installs share caching, targeting and failure behavior."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import package_install
from daecore.inference import accelerator


@pytest.mark.parametrize('location', ['path', 'target', 'current', 'both', 'missing'])
def test_installer_resolution(tmp_path, monkeypatch, location):
    """A runtime's bundled uv outranks whatever uv is on PATH."""
    target = tmp_path / 'target' / 'python'
    current = tmp_path / 'current' / 'python'
    name = 'uv.exe' if sys.platform == 'win32' else 'uv'
    monkeypatch.setattr(package_install.sys, 'executable', str(current))
    on_path = location in {'path', 'both'}
    monkeypatch.setattr(package_install.shutil, 'which', lambda _: '/tools/uv' if on_path else None)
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
    prefix = [uv, 'pip', 'install', '--python', '/target/python'] if uv else ['/target/python', '-m', 'pip', 'install']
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
