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


def test_managed_runtime_requires_ownership_before_creating_files(tmp_path):
    target = tmp_path / 'runtime/daecore-test'
    with pytest.raises(ValueError, match='ownership initializer'):
        package_install.create_runtime(target)
    assert not target.exists()


def test_managed_creation_is_enrolled_and_pinned_during_uv(tmp_path, monkeypatch):
    from daecore import runtime_use
    from daecore.daemon.runtime import enroll_runtime

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('UV_OFFLINE', '1')
    target = tmp_path / 'runtime/daecore-test'
    run = subprocess.run
    observed = []

    def inspect(command, **kwargs):
        if command[1] == 'venv':
            observed.append(runtime_use.runtime_use_record(target)['state'])
            with pytest.raises(OSError):
                runtime_use.RuntimeUsePin(target, exclusive=True)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', inspect)
    package_install.create_runtime(target, initialize=enroll_runtime)
    assert observed == ['staged']
    assert package_install.runtime_executable(target, 'python').is_file()
    with runtime_use.RuntimeUsePin(target, exclusive=True):
        pass


@pytest.mark.parametrize('unknown_neighbor', [False, True])
def test_failed_uv_creation_is_retired_and_same_target_can_retry(tmp_path, monkeypatch, unknown_neighbor):
    from daecore import runtime_use
    from daecore.daemon.runtime_install import install_side_by_side

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('UV_OFFLINE', '1')
    config = tmp_path / 'uv.toml'
    config.write_text('invalid = [', encoding='utf-8')
    monkeypatch.setenv('UV_CONFIG_FILE', str(config))
    target = home / 'runtime/daecore-retry'
    unknown = home / 'runtime/daecore-untracked'
    if unknown_neighbor:
        unknown.mkdir(parents=True)
        (unknown / 'operator-note').write_bytes(b'preserve unknown ownership')
    installed = []

    def install(runtime, requirement):
        # Package installation is outside this creation/retirement test. The
        # real venv and its process-use enrollment must already exist here.
        installed.append((runtime, requirement))
        assert package_install.runtime_executable(runtime, 'python').is_file()
        assert runtime_use.runtime_use_record(runtime)['state'] == 'staged'

    failed = install_side_by_side(target_version='retry', runtime_root=target.parent, pip_install=install)
    assert failed.status == 'error' and 'Failed to parse' in failed.detail
    assert installed == []
    assert not target.exists()
    if not unknown_neighbor:
        from daecore.daemon.runtime import relocation_runtimes

        assert relocation_runtimes(home) == ()
    monkeypatch.delenv('UV_CONFIG_FILE')
    retried = install_side_by_side(target_version='retry', runtime_root=target.parent, pip_install=install)
    assert retried.status == 'staged', retried.detail
    assert installed == [(target, 'retry')]
    if unknown_neighbor:
        assert (unknown / 'operator-note').read_bytes() == b'preserve unknown ownership'


def _policy_wheel(directory):
    name = 'daecore-policy-proof-' + hashlib.sha256(str(directory).encode()).hexdigest()[:8]
    stem = name.replace('-', '_') + '-0.0.0'
    directory.mkdir()
    wheel = directory / f'{stem}-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w') as writer:
        writer.writestr(f'{stem}.dist-info/METADATA', f'Metadata-Version: 2.1\nName: {name}\nVersion: 0.0.0\n')
        writer.writestr(f'{stem}.dist-info/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        writer.writestr(f'{stem}.dist-info/RECORD', '')
    return name, wheel


def test_runtime_copy_keeps_python_and_installed_console_scripts_usable(tmp_path, monkeypatch):
    from daecore.private_files import create_private_directory
    from daecore.subprocesses import no_window_kwargs
    from daecore.tree_copy import copy_private_tree

    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    source, target = tmp_path / 'source', tmp_path / 'target'
    package_install.create_runtime(source)
    wheel = tmp_path / 'portable_probe-1.0-py3-none-any.whl'
    files = {
        'portable_probe.py': 'import sys\ndef main():\n print(sys.prefix)\n',
        'portable_probe-1.0.dist-info/METADATA': 'Metadata-Version: 2.1\nName: portable-probe\nVersion: 1.0\n',
        'portable_probe-1.0.dist-info/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
        'portable_probe-1.0.dist-info/entry_points.txt': '[console_scripts]\nportable-probe = portable_probe:main\n',
    }
    files['portable_probe-1.0.dist-info/RECORD'] = ''.join(
        f'{name},,\n' for name in [*files, 'portable_probe-1.0.dist-info/RECORD'])
    with zipfile.ZipFile(wheel, 'w') as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    package_install.install_packages(str(package_install.runtime_executable(source, 'python')), (str(wheel),))
    create_private_directory(target)
    copy_private_tree(source, target)
    for name, args in (
        ('portable-probe', []), ('python', ['-I', '-c', 'import sys; print(sys.prefix)']),
    ):
        completed = subprocess.run([str(package_install.runtime_executable(target, name)), *args],
                                   capture_output=True, text=True, check=True, **no_window_kwargs())
        assert Path(completed.stdout.strip()).resolve() == target.resolve(), completed.stdout


def test_runtime_creation_preserves_an_occupied_directory(tmp_path):
    root = tmp_path / 'runtime'
    root.mkdir()
    owned = root / 'operator-data'
    owned.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):
        package_install.create_runtime(root)
    assert owned.read_bytes() == b'preserve'
    assert list(root.iterdir()) == [owned]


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


def test_accelerator_install_adds_only_its_locked_overlay(monkeypatch):
    uv = '/tools/uv'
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
    assert calls == [[
        uv, 'pip', 'install', '--resolution', 'highest', '--python', '/target/python', '--require-hashes',
        '-r', str(package_install.RELEASE_LISTS / 'overlay-cuda.lock'),
    ]], 'the runtime holds the base list, so the overlay lands over it'


@pytest.mark.parametrize('second', [(True, ''), (False, 'still refused')])
def test_a_failed_accelerator_check_is_repeated_once_with_every_package_file(monkeypatch, second):
    """Files a release leaves out must never be why a device ends up on the CPU."""
    verdicts = iter([(False, 'missing'), (False, 'a library is missing'), second])
    restored = []
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda *a, **kw: next(verdicts))
    monkeypatch.setattr(package_install, 'install_overlay', lambda *a, **kw: None)
    monkeypatch.setattr(package_install, 'restore_unused_files', lambda runtime: restored.append(runtime) or True)
    plan = accelerator.runtime_install_plan('cuda')
    if second[0]:
        accelerator.ensure_runtime_provider(plan, python_executable='/target/bin/python')
    else:
        with pytest.raises(RuntimeError, match='still refused'):
            accelerator.ensure_runtime_provider(plan, python_executable='/target/bin/python')
    assert restored == [Path('/target')] and list(verdicts) == []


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
        package_install.install_packages('/target/python', ('daecore==0.2.0',), timeout=900)
    assert len(calls) == 1


def test_published_updates_use_the_shared_installer(monkeypatch, tmp_path):
    from daecore.daemon.runtime_install import install_side_by_side

    calls = []
    monkeypatch.setattr(package_install, 'install_packages', lambda *args, **kwargs: calls.append((args, kwargs)))
    result = install_side_by_side(
        target_version="0.2.0", runtime_root=tmp_path / 'runtime',
        create_venv=lambda path: path.mkdir(), validate=lambda path: None,
    )
    assert result.status == "staged"
    assert [Path(args[0]).parent.parent for args, _options in calls] == [tmp_path / 'runtime' / "daecore-0.2.0"] * 2
    assert calls[0][0][1] == ('--require-hashes', '-r', str(package_install.RELEASE_LISTS / 'runtime.lock'),
                              '-r', str(package_install.RELEASE_LISTS / 'core.lock'))
    assert calls[1][0][1] == ('--no-deps', 'daecore==0.2.0')
    assert all(options == {'compile': True, 'uv': None} for _args, options in calls), \
        'published installs use the installer source installs use'


@pytest.mark.parametrize('explicit', [False, True])
def test_real_uv_ignores_workspace_configuration_and_keeps_explicit_policy(tmp_path, monkeypatch, explicit):
    uv = package_install.uv_executable(sys.executable)
    if uv is None:
        pytest.skip('prepared runtime has no uv')
    _name, wheel = _policy_wheel(tmp_path / 'wheels')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'uv.toml').write_text('malformed = [')
    (workspace / 'pyproject.toml').write_text('[tool.uv.workspace]\nmembers = ["*"]\n')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.delenv('UV_NO_CONFIG', raising=False)
    monkeypatch.delenv('UV_CONFIG_FILE', raising=False)
    if explicit:
        monkeypatch.setenv('UV_CONFIG_FILE', str(workspace / 'uv.toml'))
    real_run = subprocess.run

    def dry_run(command, **kwargs):
        assert command[0] == uv
        return real_run([*command, '--dry-run', '--offline'], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', dry_run)
    if explicit:
        with pytest.raises(RuntimeError, match='Failed to parse'):
            package_install.install_packages(sys.executable, (str(wheel),))
    else:
        package_install.install_packages(sys.executable, (str(wheel),))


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
    name, wheel = _policy_wheel(tmp_path / 'wheels')
    wheels = wheel.parent
    real_run = subprocess.run

    def dry_run(command, **kwargs):
        return real_run([*command, '--dry-run', '--offline'], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', dry_run)
    with pytest.raises(RuntimeError, match='No solution found'):
        package_install.install_packages(sys.executable, (name + '==0.0.0',))
    if level == 'environment':
        monkeypatch.setenv('UV_NO_INDEX', '1')
        monkeypatch.setenv('UV_FIND_LINKS', str(wheels))
    else:
        policy = (user if level == 'user' else system) / 'uv/uv.toml'
        policy.parent.mkdir(parents=True)
        policy.write_text('[pip]\nno-index = true\nfind-links = [' + json.dumps(wheels.as_uri()) + ']\n', encoding='utf-8')
    package_install.install_packages(sys.executable, (name + '==0.0.0',))


def test_only_a_managed_runtime_without_an_operator_cache_gets_its_own(tmp_path, monkeypatch):
    runtime = tmp_path / 'runtime/daecore-test'
    monkeypatch.delenv('UV_CACHE_DIR', raising=False)
    assert package_install.package_cache(runtime) == tmp_path / 'runtime' / package_install.PACKAGE_CACHE_NAME
    assert package_install.package_cache(tmp_path / 'elsewhere/environment') is None
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'chosen'))
    assert package_install.package_cache(runtime) is None


def _plain_wheel(directory, name, version):
    directory.mkdir(exist_ok=True)
    stem = f'{name}-{version}'
    wheel = directory / f'{stem}-py3-none-any.whl'
    files = {
        f'{name}/__init__.py': f'VERSION = {version!r}\n' + '# a megabyte the runtime uses\n' * 36_000,
        f'{stem}.dist-info/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
        f'{stem}.dist-info/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    files[f'{stem}.dist-info/RECORD'] = ''.join(f'{path},,\n' for path in [*files, f'{stem}.dist-info/RECORD'])
    with zipfile.ZipFile(wheel, 'w') as archive:
        for path, value in files.items():
            archive.writestr(path, value)
    return str(wheel)


def test_cleanup_bounds_the_package_cache_beside_managed_runtimes(tmp_path, monkeypatch):
    from daecore.daemon.runtime import enroll_runtime

    if package_install.uv_executable(sys.executable) is None:
        pytest.skip('prepared runtime has no uv')
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.delenv('UV_CACHE_DIR', raising=False)
    runtime = home / 'runtime/daecore-test'
    cache = home / 'runtime' / package_install.PACKAGE_CACHE_NAME
    package_install.create_runtime(runtime, initialize=enroll_runtime)
    python = str(package_install.runtime_executable(runtime, 'python'))
    names = ('daecore_core', 'cache_probe')
    own_builds_left, budget_passed = (cache, 'changed', 'Daecore', True), (cache, 'changed', 'cached', True)

    def install(version):
        for name in names:
            package_install.install_packages(python, ('--no-deps', _plain_wheel(tmp_path / 'wheels', name, version)))

    def cached(name, version):
        return list(cache.rglob(f'{name}-{version}.dist-info'))

    def collected():
        return [(item.path, item.status, item.reason.split()[0], item.bytes_removed > 0)
                for item in package_install.collect_package_cache(home)]

    install('0.0.1')
    assert cached('daecore_core', '0.0.1') and cached('cache_probe', '0.0.1')
    (home / 'runtime-update.json').write_text('{}', encoding='utf-8')
    assert collected() == [], 'nothing is judged while an update is pending'
    (home / 'runtime-update.json').unlink()
    with monkeypatch.context() as tight:
        if sys.platform != 'darwin':  # uv clones files there, so no link shows that a runtime uses one
            # Half the megabyte the runtime uses: counting linked files would pass this budget.
            tight.setattr(package_install, '_UNUSED_CACHE_BUDGET', 512 * 1024)
        assert collected() == [own_builds_left]
    assert not cached('daecore_core', '0.0.1') and cached('cache_probe', '0.0.1')

    install('0.0.2')  # The first probe build is now a megabyte nothing uses.
    assert collected() == [own_builds_left]
    assert cached('cache_probe', '0.0.1'), 'an unused package within the budget stays for the next install'
    monkeypatch.setattr(package_install, '_UNUSED_CACHE_BUDGET', 512 * 1024)
    assert collected() == [budget_passed]
    assert not list(cache.rglob('*.dist-info'))
    for name in names:
        assert "VERSION = '0.0.2'" in next(runtime.rglob(f'{name}/__init__.py')).read_text(encoding='utf-8')
    assert collected() == []
