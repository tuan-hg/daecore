"""Source updates must supply both repository-owned distributions."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from daecore import package_install
from daecore.cli import update_build
from daecore.cli.commands import update as update


@pytest.mark.parametrize('with_native', [False, True])
@pytest.mark.parametrize('install_fails', [False, True])
def test_build_supplies_local_packages_and_cleans_up(tmp_path, monkeypatch, with_native, install_fails):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'pyproject.toml').write_text('[project]\nname="daecore"\n')
    if with_native:
        (source / 'core').mkdir()
        (source / 'core/pyproject.toml').write_text('[project]\nname="daecore-core"\n')
    built = set()

    def build(command, **kwargs):
        assert command[:5] == ['/tools/uv', 'build', '--wheel', '--python', sys.executable]
        # uv reads no settings from the folder the operator runs the update in.
        uv_project = Path(kwargs['env']['UV_PROJECT'])
        assert (uv_project / 'uv.toml').read_text(encoding='utf-8') == ''
        directory = Path(command[command.index('--out-dir') + 1])
        # uv writes only to a private folder; the work group's owner moves
        # each finished wheel in.
        assert directory.name != 'payload' and 'source-wheels' not in str(directory)
        project = Path(command[-1])
        name = 'daecore_core' if project.name == 'core' else 'daecore'
        (directory / f'{name}-0.1.0-py3-none-any.whl').touch()
        built.add(name)
        return 0

    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    monkeypatch.setattr(update, '_run', build)

    class InstallFailed(Exception):
        pass

    with pytest.raises(InstallFailed) if install_fails else nullcontext():
        with update_build.source_wheels(str(source), run=update._run) as (wheels, version, _core):
            assert len(wheels) == (2 if with_native else 1) and version == '0.1.0'
            assert all(Path(wheel).exists() for wheel in wheels)
            assert {Path(wheel).parent.name for wheel in wheels} == {'payload'}, 'one work payload holds every wheel'
            if install_fails:
                raise InstallFailed
    assert built == ({'daecore', 'daecore_core'} if with_native else {'daecore'})
    assert not Path(wheels[0]).parent.exists()


def test_core_build_failure_stops_before_install_and_cleans_up(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'core').mkdir(parents=True)
    (source / 'core/pyproject.toml').write_text('[project]\nname="daecore-core"\n')
    directories = []

    def refuse(command, **_kwargs):
        assert Path(command[-1]) == source / 'core'
        directories.append(Path(command[command.index('--out-dir') + 1]))
        return 1

    monkeypatch.setattr(update, '_run', refuse)
    with pytest.raises(RuntimeError, match='failed to build daecore-core'):
        with update_build.source_wheels(str(source), run=update._run):
            pytest.fail('a failed native build must not yield installable artifacts')
    assert len(directories) == 1 and not directories[0].exists()


def _built_wheels(tmp_path):
    build = tmp_path / 'build'
    build.mkdir()
    wheels = tuple(str(build / name) for name in ('daecore-0.1.0-py3-none-any.whl', 'daecore_core-0.1.0-py3-none-any.whl'))
    for wheel in wheels:
        Path(wheel).write_bytes(b'wheel')
    return wheels


def test_runtime_installs_both_local_wheels_in_one_resolution(tmp_path, monkeypatch):
    from types import SimpleNamespace

    uv = '/tools/uv'
    commands = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: uv)

    def run(command, **kwargs):
        commands.append(command)
        assert all(Path(item).is_file() for item in command[-2:]), 'the installer reads existing wheel files'
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    wheels = _built_wheels(tmp_path)
    venv = tmp_path / 'runtime'
    venv.mkdir()
    update._runtime_pip_install(wheels)(venv, '0.1.0')
    assert len(commands) == 1
    assert '--no-deps' not in commands[0], 'third-party dependencies must still resolve'
    assert all(isinstance(item, str) for item in commands[0]), 'the installer receives every argument as text'
    python = str(package_install.runtime_executable(venv, 'python'))
    assert commands[0][:6] == [uv, 'pip', 'install', '--compile-bytecode', '--python', python]
    copies = [Path(item) for item in commands[0][-2:]]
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
        update._runtime_pip_install(_built_wheels(tmp_path))(venv, '0.1.0')
    source = tmp_path / 'source'
    source.mkdir()
    with pytest.raises(RuntimeError, match='uv installer'):
        with update_build.source_wheels(str(source), run=update._run):
            pytest.fail('a source build without uv must not yield')


def test_private_wheel_copies_are_removed_even_when_the_install_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    copies: list[Path] = []

    def refuse(_python, requirements, **_kwargs):
        copies.extend(Path(item) for item in requirements)
        raise RuntimeError('resolution failed')

    monkeypatch.setattr(package_install, 'install_packages', refuse)
    wheels = _built_wheels(tmp_path)
    venv = tmp_path / 'runtime'
    venv.mkdir()
    with pytest.raises(RuntimeError, match='resolution failed'):
        update._runtime_pip_install(wheels)(venv, '0.1.0')
    assert len(copies) == 2 and not any(copy.exists() for copy in copies)
    assert list(venv.iterdir()) == []
    assert all(Path(wheel).is_file() for wheel in wheels), 'the shared wheels are untouched'
