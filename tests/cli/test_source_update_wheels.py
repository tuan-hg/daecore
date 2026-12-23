"""Source updates must supply both repository-owned distributions."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import package_install, source_build
from tests._helpers.source_update import install_tree

_CORE_PROJECT = '[project]\nname="daecore-core"\n[tool.daecore-core]\nbuild-inputs = ["pyproject.toml"]\n'


def _build(source: Path, wheel_dir: Path) -> source_build.SourceWheels:
    wheel_dir.mkdir()
    return source_build.build_wheels(
        source, wheel_dir, uv='/tools/uv', python=sys.executable, say=lambda _text: None,
    )


@pytest.mark.parametrize('with_native', [False, True])
def test_build_supplies_local_packages(tmp_path, monkeypatch, with_native):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'pyproject.toml').write_text('[project]\nname="daecore"\n')
    if with_native:
        (source / 'core').mkdir()
        (source / 'core/pyproject.toml').write_text(_CORE_PROJECT)
    built = set()
    wheel_dir = tmp_path / 'wheels'

    def build(command, **kwargs):
        assert command[:5] == ['/tools/uv', 'build', '--wheel', '--python', sys.executable]
        # uv reads no settings from the folder the operator runs the update in.
        assert (Path(kwargs['cwd']) / 'uv.toml').read_text(encoding='utf-8') == ''
        directory = Path(command[command.index('--out-dir') + 1])
        # uv writes only to a private folder; each finished wheel then moves out of it.
        assert directory != wheel_dir
        project = Path(command[-1])
        name = 'daecore_core' if project.name == 'core' else 'daecore'
        # Core's isolated build installs its tools only from the list beside it, and only by hash.
        locked = ['--build-constraints', str(project / 'build-tools.lock'), '--require-hashes']
        assert [part for part in command if part in locked] == (locked if project.name == 'core' else [])
        (directory / f'{name}-0.1.0-py3-none-any.whl').touch()
        built.add(name)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(source_build, 'subprocess', SimpleNamespace(run=build, STDOUT=subprocess.STDOUT))
    wheels = _build(source, wheel_dir)
    assert wheels.version == '0.1.0' and len(wheels.wheels) == (2 if with_native else 1)
    assert {Path(wheel).parent for wheel in wheels.wheels} == {wheel_dir}
    assert built == ({'daecore', 'daecore_core'} if with_native else {'daecore'})


def test_core_build_failure_stops_before_install(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'core').mkdir(parents=True)
    (source / 'core/pyproject.toml').write_text(_CORE_PROJECT)
    directories = []

    def refuse(command, **_kwargs):
        assert Path(command[-1]) == source / 'core'
        directories.append(Path(command[command.index('--out-dir') + 1]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(source_build, 'subprocess', SimpleNamespace(run=refuse, STDOUT=subprocess.STDOUT))
    with pytest.raises(RuntimeError, match='failed to build daecore-core'):
        _build(source, tmp_path / 'wheels')
    assert len(directories) == 1 and not directories[0].exists()
    assert list((tmp_path / 'wheels').iterdir()) == []


def _built_wheels(tmp_path):
    build = tmp_path / 'build'
    build.mkdir()
    wheels = tuple(str(build / name) for name in ('daecore-0.1.0-py3-none-any.whl', 'daecore_core-0.1.0-py3-none-any.whl'))
    for wheel in wheels:
        Path(wheel).write_bytes(b'wheel')
    return wheels


def test_runtime_installs_the_locked_dependencies_and_then_both_local_wheels(tmp_path, monkeypatch):
    uv = '/tools/uv'
    commands = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: uv)

    def run(command, **kwargs):
        commands.append(command)
        if '--no-deps' in command:
            assert all(Path(item).is_file() for item in command[-2:]), 'the installer reads existing wheel files'
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    wheels = _built_wheels(tmp_path)
    venv = tmp_path / 'runtime'
    venv.mkdir()
    install_tree(tmp_path, wheels, venv)
    assert len(commands) == 2
    locked, local = commands
    assert all(isinstance(item, str) for command in commands for item in command), \
        'the installer receives every argument as text'
    python = str(package_install.runtime_executable(venv, 'python'))
    prefix = [uv, 'pip', 'install', '--resolution', 'highest', '--compile-bytecode', '--python', python]
    assert locked[:9] == [*prefix, '--require-hashes'], 'third-party dependencies install by hash'
    assert [Path(item).name for item in locked if item.endswith('.lock')] == ['runtime.lock'], \
        'a local build brings its own core, so the core lock stays out'
    assert local[:9] == [*prefix, '--no-deps']
    copies = [Path(item) for item in local[-2:]]
    assert [copy.name for copy in copies] == [Path(wheel).name for wheel in wheels]
    assert all(venv not in copy.parents and tmp_path not in copy.parents for copy in copies), \
        'the installer reads private copies outside both the candidate and the shared work group'
    assert not any(copy.exists() for copy in copies), 'the copies are gone once the install finished'
    assert list(venv.iterdir()) == [], 'the candidate carries only what the installer wrote'


def test_a_runtime_without_uv_refuses_instead_of_falling_back(tmp_path, monkeypatch):
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: None)
    monkeypatch.setattr(package_install.subprocess, 'run', lambda *_a, **_k: pytest.fail('no installer may run'))
    venv = tmp_path / 'runtime'
    venv.mkdir()
    with pytest.raises(RuntimeError, match='uv installer'):
        install_tree(tmp_path, _built_wheels(tmp_path), venv)


def test_private_wheel_copies_are_removed_even_when_the_install_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    copies: list[Path] = []

    def refuse(_python, requirements, **_kwargs):
        if '--no-deps' in requirements:
            copies.extend(Path(item) for item in requirements if item.endswith('.whl'))
            assert all(copy.is_file() for copy in copies), 'the installer reads existing wheel files'
            raise RuntimeError('resolution failed')

    monkeypatch.setattr(package_install, 'install_packages', refuse)
    wheels = _built_wheels(tmp_path)
    venv = tmp_path / 'runtime'
    venv.mkdir()
    with pytest.raises(RuntimeError, match='resolution failed'):
        install_tree(tmp_path, wheels, venv)
    assert [copy.name for copy in copies] == [Path(wheel).name for wheel in wheels]
    assert not any(copy.exists() for copy in copies), 'the copies are gone even though the install failed'
    assert list(venv.iterdir()) == []
    assert all(Path(wheel).is_file() for wheel in wheels), 'the shared wheels are untouched'
