"""Source updates must supply both repository-owned distributions."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest

from daecore.cli import update_commands as update


@pytest.mark.parametrize('with_native', [False, True])
@pytest.mark.parametrize('install_fails', [False, True])
def test_build_supplies_local_packages_and_cleans_up(tmp_path, monkeypatch, with_native, install_fails):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'pyproject.toml').write_text('[project]\nname="daecore"\n')
    if with_native:
        (source / 'native').mkdir()
        (source / 'native/pyproject.toml').write_text('[project]\nname="daecore-core"\n')
    built = set()

    def build(command, **_kwargs):
        directory = Path(command[command.index('-w') + 1])
        project = Path(command[-1])
        name = 'daecore_core' if project.name == 'native' else 'daecore'
        (directory / f'{name}-0.1.0-py3-none-any.whl').touch()
        built.add(name)
        return 0

    monkeypatch.setattr(update, '_run', build)

    class InstallFailed(Exception):
        pass

    with pytest.raises(InstallFailed) if install_fails else nullcontext():
        with update._build_source_wheels(str(source)) as (wheels, version, work):
            assert len(wheels) == (2 if with_native else 1) and version == '0.1.0'
            assert all(Path(wheel).exists() for wheel in wheels)
            assert all(Path(wheel).parent == work / 'payload' for wheel in wheels)
            if install_fails:
                raise InstallFailed
    assert built == ({'daecore', 'daecore_core'} if with_native else {'daecore'})
    assert not Path(wheels[0]).parent.exists()


def test_core_build_failure_stops_before_install_and_cleans_up(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'native').mkdir(parents=True)
    (source / 'native/pyproject.toml').write_text('[project]\nname="daecore-core"\n')
    directories = []

    def refuse(command, **_kwargs):
        assert Path(command[-1]) == source / 'native'
        directories.append(Path(command[command.index('-w') + 1]))
        return 1

    monkeypatch.setattr(update, '_run', refuse)
    with pytest.raises(RuntimeError, match='failed to build daecore-core'):
        with update._build_source_wheels(str(source)):
            pytest.fail('a failed native build must not yield installable artifacts')
    assert len(directories) == 1 and not directories[0].exists()


@pytest.mark.parametrize('uv', [None, '/tools/uv'])
def test_runtime_installs_both_local_wheels_in_one_resolution(tmp_path, monkeypatch, uv):
    from types import SimpleNamespace

    from daecore import package_install

    commands = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: uv)

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    wheels = ('/build/daecore.whl', '/build/daecore_core.whl')
    update._runtime_pip_install(wheels, work_path=tmp_path / 'work' / ('source-wheels-' + 'a' * 32))(tmp_path, '0.1.0')
    assert len(commands) == 1
    assert commands[0][-2:] == list(wheels)
    assert '--no-deps' not in commands[0], 'third-party dependencies must still resolve'
